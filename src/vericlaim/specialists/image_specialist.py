"""Multimodal Image Specialist handling synthetic SVGs and real raster damage photos."""

from __future__ import annotations

import asyncio
import io
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from vericlaim.config import Settings, get_settings
from vericlaim.llm.client import LiteLLMClient, LLMUnavailableError
from vericlaim.schemas.claim_input import AttachmentRef, ClaimBundle, ErrorState
from vericlaim.schemas.decision import StageTelemetry
from vericlaim.schemas.evidence_store import EvidenceItem, SourceType
from vericlaim.specialists.base import SpecialistResult, make_evidence_id
from vericlaim.vision import (
    VisionModelIntegrityError,
    VisionPrediction,
    compute_phash64,
    compute_sha256_bytes,
    get_cached_predictor,
)

IMAGE_EXTENSIONS = {".svg", ".png", ".jpg", ".jpeg", ".webp"}


class VisionDamageExtraction(BaseModel):
    """Structured output schema enforced for Vision LLM calls."""

    zone: str = Field(description="Affected vehicle zone in French or English.")
    severity: Literal["none", "minor", "moderate", "severe"]
    damage_detected: bool
    summary: str = Field(description="Factual one-sentence summary of visible vehicle damage.")
    confidence: float = Field(ge=0.0, le=1.0)


def _rasterize_svg_to_png(svg_bytes: bytes) -> bytes:
    """Convert SVG XML bytes to PNG bytes using CairoSVG (lazy import for Windows portability)."""
    import cairosvg  # noqa: PLC0415

    return cairosvg.svg2png(bytestring=svg_bytes)  # type: ignore[no-any-return]


def _extract_svg_semantics(svg_bytes: bytes) -> dict[str, str | bool | None]:
    """Extract deterministic structural cues and labels from synthetic SVG fixtures."""
    root = ET.fromstring(svg_bytes)
    root_tag = root.tag.split("}")[-1].lower()
    if root_tag != "svg":
        raise ValueError(f"Balise racine SVG invalide : <{root_tag}>.")

    width_attr = (root.attrib.get("width") or "").strip().lower()
    height_attr = (root.attrib.get("height") or "").strip().lower()
    if width_attr in {"0", "0px"} or height_attr in {"0", "0px"}:
        raise ValueError("Dimensions SVG nulles (width/height=0).")

    texts: list[str] = []
    drawable_count = 0
    has_red_damage_marker = False
    drawable_tags = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "image"}
    for el in root.iter():
        tag = el.tag.split("}")[-1].lower()
        if tag in drawable_tags:
            drawable_count += 1
        if tag in {"title", "desc", "text", "tspan"} and el.text and el.text.strip():
            texts.append(el.text.strip())
        fill = (el.attrib.get("fill") or "").lower()
        stroke = (el.attrib.get("stroke") or "").lower()
        if "#dc4b4b" in fill or "#a82222" in stroke:
            has_red_damage_marker = True

    if drawable_count == 0 and not texts:
        raise ValueError("SVG vide sans elements visuels ni texte.")

    combined = " ".join(texts).lower()
    no_damage_cue = any(
        phrase in combined for phrase in ("aucun dommage", "intact", "sans dommage", "no damage")
    )
    damage_cue = any(
        kw in combined
        for kw in (
            "dommage",
            "damage",
            "impact",
            "choc",
            "rayure",
            "enfoncement",
            "fissure",
            "bosse",
            "dent",
            "scratch",
        )
    )
    zone = "vehicule"
    if "portiere avant gauche" in combined:
        zone = "portiere avant gauche"
    elif "pare-chocs avant" in combined or "vue avant" in combined:
        zone = "pare-chocs avant"
    elif "arriere" in combined:
        zone = "arriere"
    elif "lateral" in combined:
        zone = "cote gauche"

    damage_detected: bool | None
    if has_red_damage_marker and not no_damage_cue:
        severity = "moderate"
        damage_detected = True
    elif no_damage_cue:
        severity = "none"
        damage_detected = False
    elif damage_cue:
        severity = "minor"
        damage_detected = True
    else:
        severity = "undetermined"
        damage_detected = None

    return {
        "zone": zone,
        "severity": severity,
        "damage_detected": damage_detected,
        "raw_text": " | ".join(texts),
    }


def _extract_exif_date(img: Image.Image) -> str | None:
    """Extract ISO YYYY-MM-DD capture date from EXIF DateTimeOriginal or DateTime."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        raw = exif.get(36867)
        if not raw:
            exif_ifd = exif.get_ifd(0x8769)
            raw = exif_ifd.get(36867) if exif_ifd else None
        if not raw:
            raw = exif.get(306)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        if isinstance(raw, str) and len(raw) >= 10:
            date_part = raw[:10].replace(":", "-")
            return date_part
    except Exception:
        return None
    return None


def _check_raster_quality(
    image_bytes: bytes,
) -> tuple[bool, str | None, bytes | None, dict[str, object]]:
    """Validate raster readability, resolution, sharpness, and EXIF capture metadata."""
    if not image_bytes:
        return False, "Image vide (0 octet).", None, {}
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif_date = _extract_exif_date(img)
            rgb = img.convert("RGB")
            width, height = rgb.size
            if width < 64 or height < 64:
                return False, f"Resolution insuffisante ({width}x{height}).", None, {}
            gray = np.asarray(rgb.convert("L"), dtype=np.float32)
            # Discrete 2D Laplacian sharpness proxy
            lap = (
                gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
                - 4.0 * gray[1:-1, 1:-1]
            )
            sharpness = float(np.var(lap))
            if sharpness < 12.0:
                return (
                    False,
                    f"Image trop floue ou uniforme (variance={sharpness:.2f}).",
                    None,
                    {},
                )
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            image_sha256 = compute_sha256_bytes(image_bytes)
            image_phash = compute_phash64(rgb)
            meta: dict[str, object] = {
                "width": width,
                "height": height,
                "sharpness_var": round(sharpness, 2),
                "exif_date": exif_date,
                "image_sha256": image_sha256,
                "image_phash": image_phash,
            }
            return True, None, buf.getvalue(), meta
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"Image illisible ou corrompue ({exc}).", None, {}


class ImageDamageSpecialist:
    """Analyzes SVG and raster images with quality gating, YOLO11s-seg ONNX, and optional VLM."""

    def __init__(
        self,
        llm_client: LiteLLMClient | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.llm_client = llm_client or LiteLLMClient()
        self.settings = settings or get_settings()

    def _run_local_vision(self, raw_bytes: bytes) -> tuple[VisionPrediction | None, str | None]:
        """Run local ONNX Runtime YOLO predictor if configured and intact."""
        model_dir = self.settings.resolve_vision_model_dir()
        if model_dir is None:
            return None, None
        thr_path = (
            self.settings.vision_thresholds_path
            if model_dir == self.settings.vision_model_dir
            else (model_dir / "vision_thresholds.json")
        )
        effective_thr = thr_path if thr_path.exists() else None
        try:
            predictor = get_cached_predictor(
                model_dir,
                thresholds_path=effective_thr,
                verify_sha256=self.settings.vision_verify_sha256,
            )
            return predictor.predict_image_bytes(raw_bytes, extract_polygons=True), None
        except VisionModelIntegrityError as exc:
            return None, str(exc)

    def _is_image_attachment(self, att: AttachmentRef) -> bool:
        if att.declared_type == "audio":
            return False
        return att.path.suffix.lower() in IMAGE_EXTENSIONS or att.declared_type == "image"

    async def _analyze_single_image(
        self,
        att: AttachmentRef,
    ) -> tuple[EvidenceItem | None, ErrorState | None, str | None, StageTelemetry]:
        start = time.perf_counter()
        filename = att.path.name
        ev_id = make_evidence_id("ev-image", att.path.stem)

        if not att.path.exists():
            msg = f"Piece image introuvable : {att.label or filename}."
            return (
                None,
                ErrorState.EXTRACTION_FAILED,
                msg,
                StageTelemetry(
                    stage=f"image:{filename}",
                    status="error",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    error_state=ErrorState.EXTRACTION_FAILED,
                    detail=msg,
                ),
            )

        raw_bytes = await asyncio.to_thread(att.path.read_bytes)
        suffix = att.path.suffix.lower()

        if suffix == ".svg":
            try:
                svg_meta = _extract_svg_semantics(raw_bytes)
            except (ET.ParseError, ValueError) as exc:
                msg = f"SVG invalide ou vide ({filename}) : {exc}"
                return (
                    None,
                    ErrorState.LOW_QUALITY,
                    msg,
                    StageTelemetry(
                        stage=f"image:{filename}",
                        status="error",
                        latency_ms=(time.perf_counter() - start) * 1000.0,
                        error_state=ErrorState.LOW_QUALITY,
                        detail=msg,
                    ),
                )

            png_bytes: bytes | None = None
            try:
                png_bytes = await asyncio.to_thread(_rasterize_svg_to_png, raw_bytes)
                if not png_bytes:
                    png_bytes = None
            except Exception:
                png_bytes = None

            if self.llm_client.is_enabled and png_bytes is not None:
                try:
                    vision_out, stats = await self.llm_client.complete_structured(
                        system_prompt=(
                            "Tu es un expert en evaluation de dommages automobiles. "
                            "Analyse l'image et retourne uniquement des faits observables."
                        ),
                        user_prompt=(
                            f"Analyse cette image ({filename}) et decris la zone, la gravite "
                            "(none, minor, moderate, severe) et si un dommage est visible."
                        ),
                        response_model=VisionDamageExtraction,
                        image_png_bytes=png_bytes,
                    )
                    item = EvidenceItem(
                        evidence_id=ev_id,
                        source_type=SourceType.IMAGE,
                        source_ref=f"{filename}#{vision_out.zone.replace(' ', '-')}",
                        claim=vision_out.summary,
                        confidence=vision_out.confidence,
                        attributes={
                            "zone": vision_out.zone,
                            "severity": vision_out.severity,
                            "damage_detected": vision_out.damage_detected,
                            "format": "svg->png",
                        },
                    )
                    return (
                        item,
                        None,
                        None,
                        StageTelemetry(
                            stage=f"image:{filename}",
                            status="ok",
                            latency_ms=(time.perf_counter() - start) * 1000.0,
                            prompt_tokens=stats.prompt_tokens,
                            completion_tokens=stats.completion_tokens,
                            cost_usd=stats.cost_usd,
                            used_llm=True,
                            routed_via=stats.routed_via or stats.model,
                        ),
                    )
                except LLMUnavailableError:
                    pass

            zone = str(svg_meta["zone"])
            severity = str(svg_meta["severity"])
            raw_damage = svg_meta["damage_detected"]
            damage_detected = raw_damage if isinstance(raw_damage, bool) else None
            if damage_detected is True:
                claim_text = f"L'image montre un dommage ({severity}) sur la zone : {zone}."
                confidence = 0.90
            elif damage_detected is False:
                claim_text = f"L'image ({zone}) ne montre pas de dommage notable."
                confidence = 0.87
            else:
                claim_text = (
                    f"L'image SVG ({zone}) ne comporte pas d'indice explicite ; "
                    "confirmation visuelle humaine ou Vision LLM requise."
                )
                confidence = 0.55

            attrs: dict[str, object] = {
                "zone": zone,
                "severity": severity,
                "damage_detected": damage_detected,
                "svg_text": svg_meta["raw_text"],
                "format": "svg",
            }
            if damage_detected is None:
                attrs["requires_vision_confirmation"] = True

            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=SourceType.IMAGE,
                source_ref=f"{filename}#{zone.replace(' ', '-')}",
                claim=claim_text,
                confidence=confidence,
                attributes=attrs,
            )
            return (
                item,
                None,
                None,
                StageTelemetry(
                    stage=f"image:{filename}",
                    status="ok",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    used_llm=False,
                ),
            )

        # Raster photo path (JPG / PNG / WEBP)
        ok, quality_reason, png_bytes, meta = await asyncio.to_thread(
            _check_raster_quality, raw_bytes
        )
        if not ok or png_bytes is None:
            msg = quality_reason or f"Qualite image insuffisante ({filename})."
            return (
                None,
                ErrorState.LOW_QUALITY,
                msg,
                StageTelemetry(
                    stage=f"image:{filename}",
                    status="error",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    error_state=ErrorState.LOW_QUALITY,
                    detail=msg,
                ),
            )

        # Fail closed on missing/tampered ONNX weights instead of silently falling back to a stub.
        local_pred, integrity_err = await asyncio.to_thread(self._run_local_vision, raw_bytes)
        if integrity_err is not None:
            msg = f"Integrite du modele vision compromise ({filename}) : {integrity_err}"
            return (
                None,
                ErrorState.EXTRACTION_FAILED,
                msg,
                StageTelemetry(
                    stage=f"image:{filename}",
                    status="error",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    error_state=ErrorState.EXTRACTION_FAILED,
                    detail=msg,
                ),
            )

        if self.llm_client.is_enabled:
            try:
                vision_hint = ""
                if local_pred is not None:
                    cls_hint = ", ".join(local_pred.damage_classes) or "aucun"
                    vision_hint = (
                        f" Pre-detection locale {local_pred.model_architecture}: "
                        f"classes=[{cls_hint}], "
                        f"surface_masque={local_pred.total_damage_area_pct:.2f}%, "
                        f"tier={local_pred.support_tier}."
                    )
                vision_out, stats = await self.llm_client.complete_structured(
                    system_prompt=(
                        "Tu es un expert en evaluation de dommages automobiles. "
                        "Identifie la zone touchee et la gravite observable."
                    ),
                    user_prompt=f"Analyse cette photo automobile ({filename}).{vision_hint}",
                    response_model=VisionDamageExtraction,
                    image_png_bytes=png_bytes,
                )
                merged_damage = (
                    bool(local_pred.damage_detected or vision_out.damage_detected)
                    if local_pred is not None
                    else vision_out.damage_detected
                )
                # Keep human confirmation required unless either YOLO or VLM finds concrete damage.
                requires_conf = (
                    local_pred.requires_vision_confirmation and not vision_out.damage_detected
                    if local_pred is not None and not merged_damage
                    else False
                )
                raster_attrs: dict[str, Any] = {
                    "zone": vision_out.zone,
                    "severity": vision_out.severity,
                    "damage_detected": merged_damage,
                    "format": suffix.lstrip("."),
                    "resolution": f"{meta.get('width')}x{meta.get('height')}",
                    "exif_date": meta.get("exif_date"),
                    "sharpness_var": meta.get("sharpness_var"),
                    "image_sha256": meta.get("image_sha256"),
                    "image_phash": meta.get("image_phash"),
                    "requires_vision_confirmation": requires_conf,
                    "vision_backend": (
                        "hybrid_yolo_vlm" if local_pred is not None else "vision_llm"
                    ),
                }
                if local_pred is not None:
                    raster_attrs.update(
                        {
                            "support_tier": (
                                "hybrid_vlm_confirmed"
                                if vision_out.damage_detected
                                else local_pred.support_tier
                            ),
                            "damage_classes": local_pred.damage_classes,
                            "total_mask_area_px": local_pred.total_mask_area_px,
                            "total_damage_area_pct": local_pred.total_damage_area_pct,
                            "detections": [asdict(d) for d in local_pred.detections],
                            "model_architecture": local_pred.model_architecture,
                            "model_sha256": local_pred.model_sha256,
                        }
                    )

                item = EvidenceItem(
                    evidence_id=ev_id,
                    source_type=SourceType.IMAGE,
                    source_ref=f"{filename}#{vision_out.zone.replace(' ', '-')}",
                    claim=vision_out.summary,
                    confidence=round(
                        max(
                            vision_out.confidence,
                            local_pred.top_confidence if local_pred else 0.0,
                        ),
                        4,
                    ),
                    attributes=raster_attrs,
                )
                return (
                    item,
                    None,
                    None,
                    StageTelemetry(
                        stage=f"image:{filename}",
                        status="ok",
                        latency_ms=(time.perf_counter() - start) * 1000.0,
                        prompt_tokens=stats.prompt_tokens,
                        completion_tokens=stats.completion_tokens,
                        cost_usd=stats.cost_usd,
                        used_llm=True,
                        routed_via=stats.routed_via or stats.model,
                    ),
                )
            except LLMUnavailableError:
                pass

        if local_pred is not None:
            w, h = local_pred.orig_size
            if local_pred.damage_detected:
                cls_desc = ", ".join(local_pred.damage_classes)
                tier_fr = (
                    "confirme" if local_pred.support_tier == "confirmed" else "a confirmer"
                )
                claim_text = (
                    f"Analyse locale {local_pred.model_architecture} ({tier_fr}) : "
                    f"{cls_desc} ({local_pred.total_damage_area_pct:.2f}% de surface masquee, "
                    f"gravite {local_pred.severity}, conf. max {local_pred.top_confidence:.2f})."
                )
                confidence = round(min(0.99, max(0.55, local_pred.top_confidence)), 4)
                top_cls = local_pred.damage_classes[0] if local_pred.damage_classes else "damage"
                ref = f"{filename}#{top_cls}"
            else:
                claim_text = (
                    f"Photo valide ({w}x{h}px) : aucun dommage structurel detecte par "
                    f"{local_pred.model_architecture} ; confirmation humaine requise (Clause C-03)."
                )
                confidence = 0.60
                ref = f"{filename}#no-damage"

            item = EvidenceItem(
                evidence_id=ev_id,
                source_type=SourceType.IMAGE,
                source_ref=ref,
                claim=claim_text,
                confidence=confidence,
                attributes={
                    "zone": "undetermined",
                    "severity": local_pred.severity,
                    "damage_detected": local_pred.damage_detected,
                    "support_tier": local_pred.support_tier,
                    "requires_vision_confirmation": local_pred.requires_vision_confirmation,
                    "damage_classes": local_pred.damage_classes,
                    "total_mask_area_px": local_pred.total_mask_area_px,
                    "total_damage_area_pct": local_pred.total_damage_area_pct,
                    "detections": [asdict(d) for d in local_pred.detections],
                    "vision_backend": local_pred.backend,
                    "model_architecture": local_pred.model_architecture,
                    "model_sha256": local_pred.model_sha256,
                    "format": suffix.lstrip("."),
                    "resolution": f"{w}x{h}",
                    "exif_date": meta.get("exif_date"),
                    "sharpness_var": meta.get("sharpness_var"),
                    "image_sha256": meta.get("image_sha256"),
                    "image_phash": meta.get("image_phash"),
                },
            )
            return (
                item,
                None,
                None,
                StageTelemetry(
                    stage=f"image:{filename}",
                    status="ok",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    used_llm=False,
                    routed_via=local_pred.backend,
                ),
            )

        # Degraded raster fallback when local vision is disabled/absent and no Vision API available
        with Image.open(io.BytesIO(png_bytes)) as img:
            w, h = img.size
        item = EvidenceItem(
            evidence_id=ev_id,
            source_type=SourceType.IMAGE,
            source_ref=f"{filename}#photo",
            claim=(
                f"Photo valide ({w}x{h}px) analysee sans modele vision local ni Vision LLM ; "
                "presence et gravite du dommage indeterminees (confirmation humaine requise)."
            ),
            confidence=0.50,
            attributes={
                "zone": "undetermined",
                "severity": "undetermined",
                "damage_detected": None,
                "support_tier": "undetermined",
                "vision_backend": "offline_fallback_no_model",
                "resolution": f"{w}x{h}",
                "exif_date": meta.get("exif_date"),
                "sharpness_var": meta.get("sharpness_var"),
                "image_sha256": meta.get("image_sha256"),
                "image_phash": meta.get("image_phash"),
                "requires_vision_confirmation": True,
            },
        )
        return (
            item,
            None,
            None,
            StageTelemetry(
                stage=f"image:{filename}",
                status="ok",
                latency_ms=(time.perf_counter() - start) * 1000.0,
                used_llm=False,
            ),
        )

    async def extract(self, bundle: ClaimBundle) -> SpecialistResult:
        """Process all image attachments concurrently."""
        image_atts = [att for att in bundle.attachments if self._is_image_attachment(att)]
        if not image_atts:
            return SpecialistResult(
                stage_name="image_specialist",
                notes=["Aucune piece image fournie dans le dossier."],
            )

        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(self._analyze_single_image(att)) for att in image_atts]

        result = SpecialistResult(stage_name="image_specialist")
        for task in tasks:
            item, err_state, note, telemetry = task.result()
            result.telemetry.append(telemetry)
            if item is not None:
                result.evidences.append(item)
            if err_state is not None:
                result.error_states.append(err_state)
            if note is not None:
                result.notes.append(note)
        return result
