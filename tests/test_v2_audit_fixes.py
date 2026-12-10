"""v2.0 audit regression tests verifying specialist, scoring, OCR, RAG, and blind isolation."""

from __future__ import annotations

import ast
import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytesseract
import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
from reportlab.pdfgen import canvas

from vericlaim.arbitrator import blind_arbitrator as blind_module
from vericlaim.arbitrator.citation_validator import CitationValidator
from vericlaim.auditor import ConsistencyAuditor
from vericlaim.config import get_settings
from vericlaim.eval import run_scaled_rag_benchmark
from vericlaim.fraud import FraudScorer
from vericlaim.llm import LiteLLMClient
from vericlaim.orchestrator import VeriClaimOrchestrator
from vericlaim.rag import parse_contract_clauses
from vericlaim.schemas import (
    AttachmentRef,
    ClaimBundle,
    ConsistencyAssessment,
    ConsistencyStatus,
    CoverageDecision,
    DecisionOutput,
    ErrorState,
    EvidenceItem,
    EvidenceStore,
    FraudAssessment,
    FraudRiskLevel,
    IncidentInfo,
    PolicyInfo,
    RouteDecision,
    SourceType,
)
from vericlaim.specialists import DocumentSpecialist, FormAndPolicySpecialist, ImageDamageSpecialist
from vericlaim.specialists.base import normalize_date_to_iso, normalize_eur_amount


def _offline_client() -> LiteLLMClient:
    return LiteLLMClient(get_settings().model_copy(update={"offline_mode": True}))


@pytest.mark.asyncio
async def test_offline_raster_image_sets_damage_detected_none_and_routes_human_review(
    tmp_path: Path,
) -> None:
    jpg = tmp_path / "photo_realiste.jpg"
    im = Image.new("RGB", (320, 220), color=(230, 230, 230))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 260, 170], outline=(30, 30, 30), width=6)
    draw.line([40, 40, 260, 170], fill=(190, 20, 20), width=5)
    exif = im.getexif()
    exif[306] = "2026:11:17 15:00:00"
    im.save(jpg, format="JPEG", exif=exif.tobytes())

    est = tmp_path / "devis.txt"
    est.write_text(
        "Zone: portiere avant gauche\nMontant total TTC: 1850 EUR\nDate du devis: 2026-11-18\n",
        encoding="utf-8",
    )

    bundle = ClaimBundle(
        claim_id="CLM-RASTER-OFFLINE",
        estimated_amount_eur=1850.0,
        incident=IncidentInfo(date="2026-11-17", type="collision", incident_type="collision")
        if hasattr(IncidentInfo, "type")
        else IncidentInfo(date="2026-11-17", incident_type="collision"),
        policy=PolicyInfo(
            policy_id="POL-R",
            effective_from="2026-01-01",
            effective_to="2026-12-31",
            coverage=["collision_damage"],
            deductible_eur=300.0,
        ),
        attachments=[
            AttachmentRef(declared_type="image", path=jpg, label="photo_realiste.jpg"),
            AttachmentRef(declared_type="pdf", path=est, label="devis.txt"),
        ],
        contract_path=get_settings().default_contract_path,
    )

    no_local_vision_settings = get_settings().model_copy(
        update={"offline_mode": True, "vision_local_enabled": False}
    )
    spec_res = await ImageDamageSpecialist(
        LiteLLMClient(no_local_vision_settings),
        settings=no_local_vision_settings,
    ).extract(bundle)
    assert not spec_res.error_states
    attrs = spec_res.evidences[0].attributes
    assert attrs["damage_detected"] is None
    assert attrs["severity"] == "undetermined"
    assert attrs["requires_vision_confirmation"] is True

    orch = VeriClaimOrchestrator(
        settings=no_local_vision_settings,
        persist=False,
    )
    res = await orch.process_bundle(bundle)
    assert res.decision.decision == CoverageDecision.UNDETERMINED
    assert res.decision.route == RouteDecision.HUMAN_REVIEW
    assert res.decision.fraud_risk == FraudRiskLevel.LOW
    assert "C-03" in res.decision.citations


@pytest.mark.asyncio
async def test_image_specialist_flags_empty_and_zero_size_svg_as_low_quality(
    tmp_path: Path,
) -> None:
    empty_svg = tmp_path / "empty.svg"
    empty_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")

    zero_svg = tmp_path / "zero.svg"
    zero_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0">'
        '<rect width="10" height="10"/></svg>',
        encoding="utf-8",
    )

    neutral_svg = tmp_path / "neutral.svg"
    neutral_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
        '<rect width="400" height="300" fill="#eee"/><text>Vue generale</text></svg>',
        encoding="utf-8",
    )

    bundle = ClaimBundle(
        claim_id="CLM-SVG-EDGE",
        estimated_amount_eur=1000.0,
        incident=IncidentInfo(date="2026-10-10", incident_type="collision"),
        policy=PolicyInfo(policy_id="POL-S", coverage=["collision_damage"]),
        attachments=[
            AttachmentRef(declared_type="image", path=empty_svg, label="empty.svg"),
            AttachmentRef(declared_type="image", path=zero_svg, label="zero.svg"),
            AttachmentRef(declared_type="image", path=neutral_svg, label="neutral.svg"),
        ],
    )
    res = await ImageDamageSpecialist(_offline_client()).extract(bundle)
    assert res.error_states.count(ErrorState.LOW_QUALITY) == 2
    assert len(res.evidences) == 1
    assert res.evidences[0].attributes["damage_detected"] is None
    assert res.evidences[0].attributes["severity"] == "undetermined"


def test_currency_and_date_normalization_helpers() -> None:
    assert normalize_eur_amount("1 850,50 EUR") == 1850.5
    assert normalize_eur_amount("2\u00a0450,00 €") == 2450.0
    assert normalize_eur_amount("1.850,75") == 1850.75
    assert normalize_eur_amount("1,850.25") == 1850.25
    assert normalize_eur_amount("1850") == 1850.0
    assert normalize_eur_amount("bad") is None

    assert normalize_date_to_iso("18/11/2026") == "2026-11-18"
    assert normalize_date_to_iso("18.11.2026") == "2026-11-18"
    assert normalize_date_to_iso("2026-11-18") == "2026-11-18"
    assert normalize_date_to_iso("31/02/2026") is None
    assert normalize_date_to_iso("2026-13-45") is None


@pytest.mark.asyncio
async def test_document_specialist_ocr_scanned_image_only_pdf(tmp_path: Path) -> None:
    img_p = tmp_path / "scan.png"
    im = Image.new("RGB", (1200, 620), "white")
    draw = ImageDraw.Draw(im)
    ttf = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")
    font = ImageFont.truetype(str(ttf), 34) if ttf.exists() else ImageFont.load_default(size=32)
    lines = [
        "DEVIS GARAGE ATLAS",
        "Reference: DEV-SCAN-99",
        "Zone: portiere avant gauche",
        "Total TTC: 2150,50 EUR",
        "Date du devis: 12/10/2026",
    ]
    for idx, line in enumerate(lines):
        draw.text((60, 60 + idx * 85), line, fill="black", font=font)
    im.save(img_p)

    pdf_p = tmp_path / "scanned.pdf"
    c = canvas.Canvas(str(pdf_p))
    c.drawImage(str(img_p), 30, 350, width=520, height=265)
    c.save()

    # Verify genuinely image-only PDF (no selectable text layer)
    assert "".join((pg.extract_text() or "").strip() for pg in PdfReader(str(pdf_p)).pages) == ""

    bundle = ClaimBundle(
        claim_id="CLM-OCR-TEST",
        estimated_amount_eur=2150.5,
        incident=IncidentInfo(date="2026-10-10", incident_type="collision"),
        policy=PolicyInfo(policy_id="POL-O", coverage=["collision_damage"]),
        attachments=[AttachmentRef(declared_type="pdf", path=pdf_p, label="scanned.pdf")],
    )
    res = await DocumentSpecialist(_offline_client()).extract(bundle)
    assert not res.error_states
    by_id = {e.evidence_id: e for e in res.evidences}
    assert by_id["ev-pdf-estimate-amount"].attributes["extraction_method"] == "tesseract_ocr"
    assert by_id["ev-pdf-estimate-amount"].attributes["amount_eur"] == 2150.5
    assert by_id["ev-pdf-estimate-date"].attributes["estimate_date"] == "2026-10-12"


@pytest.mark.asyncio
async def test_form_specialist_emits_invalid_input_on_malformed_or_inverted_dates() -> None:
    bundle = ClaimBundle(
        claim_id="CLM-BAD-DATES",
        estimated_amount_eur=1000.0,
        incident=IncidentInfo(date="2026-99-99", incident_type="collision"),
        policy=PolicyInfo(
            policy_id="POL-INV",
            effective_from="2026-12-31",
            effective_to="2026-01-01",
            coverage=["collision_damage"],
        ),
    )
    res = await FormAndPolicySpecialist().extract(bundle)
    assert ErrorState.INVALID_INPUT in res.error_states
    assert any("invalide" in n.lower() for n in res.notes)


def test_out_of_policy_period_not_flagged_as_fraud_and_threshold_controls_route() -> None:
    evidences = [
        EvidenceItem(
            evidence_id="ev-form-incident-date",
            source_type=SourceType.FORM,
            claim="2026-10-10",
            confidence=1.0,
            attributes={"incident_date": "2026-10-10"},
        ),
        EvidenceItem(
            evidence_id="ev-form-incident-type",
            source_type=SourceType.FORM,
            claim="collision",
            confidence=1.0,
            attributes={"incident_type": "collision", "description": "Side scrape"},
        ),
        EvidenceItem(
            evidence_id="ev-form-declared-amount",
            source_type=SourceType.FORM,
            claim="2400 EUR",
            confidence=1.0,
            attributes={"declared_amount_eur": 2400.0},
        ),
        EvidenceItem(
            evidence_id="ev-policy-coverage",
            source_type=SourceType.CONTRACT,
            claim="collision covered",
            confidence=1.0,
            attributes={"coverage": ["collision_damage"], "deductible_eur": 300.0},
        ),
        EvidenceItem(
            evidence_id="ev-policy-effective-dates",
            source_type=SourceType.CONTRACT,
            claim="Hors periode",
            confidence=1.0,
            attributes={"policy_active_on_incident_date": False},
        ),
        EvidenceItem(
            evidence_id="ev-pdf-estimate-amount",
            source_type=SourceType.PDF,
            claim="2400 EUR",
            confidence=0.98,
            attributes={"amount_eur": 2400.0, "estimate_date": "2026-10-12"},
        ),
    ]
    ctx = ConsistencyAuditor().audit(evidences)
    assert ctx.out_of_policy_period is True
    assert ctx.assessment.status == ConsistencyStatus.CONSISTENT
    assessment, risk = FraudScorer().score(ctx)
    assert risk == FraudRiskLevel.LOW
    assert assessment.score == 0.08


def test_blind_arbitrator_strict_isolation_and_citation_validator_blocks_high_fraud() -> None:
    src = inspect.getsource(blind_module)
    tree = ast.parse(src)
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module or isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
    assert "ClaimBundle" not in imported_names
    assert "AttachmentRef" not in imported_names
    assert "Path" not in imported_names

    store = EvidenceStore(
        claim_id="CLM-VAL",
        domain="auto",
        evidences=[
            EvidenceItem(
                evidence_id="ev-pdf-estimate-amount",
                source_type=SourceType.PDF,
                claim="1850 EUR",
                confidence=0.98,
                attributes={"amount_eur": 1850.0},
            ),
            EvidenceItem(
                evidence_id="ev-policy-coverage",
                source_type=SourceType.CONTRACT,
                claim="deductible 300",
                confidence=1.0,
                attributes={"deductible_eur": 300.0},
            ),
        ],
        fraud=FraudAssessment(score=0.75, signals=["Signal test"]),
        consistency=ConsistencyAssessment(
            status=ConsistencyStatus.INCONSISTENT, issues=["Mismatch"]
        ),
    )
    clauses = parse_contract_clauses(get_settings().default_contract_path)
    bad = DecisionOutput(
        claim_id="CLM-VAL",
        decision=CoverageDecision.COVERED,
        route=RouteDecision.AUTOMATIC,
        fraud_score=0.75,
        fraud_risk=FraudRiskLevel.HIGH,
        eligible_amount_eur=1550.0,
        citations=["ev-pdf-estimate-amount", "C-01", "C-05"],
        confidence=0.9,
        needs_human_review=False,
        explanation="Fraude confirmee mais couverte.",
    )
    val = CitationValidator().validate(bad, store, clauses)
    assert val.valid is False
    assert len(val.grounding_errors) >= 2


@pytest.mark.asyncio
async def test_scaled_25_clause_rag_benchmark_metrics() -> None:
    rag_res = await run_scaled_rag_benchmark(llm_client=_offline_client(), top_k=4)
    assert rag_res["total_clauses"] == 25
    assert rag_res["queries_evaluated"] >= 12
    assert rag_res["recall_at_4"] >= 0.90
    assert rag_res["precision_at_4"] > 0.30


@pytest.mark.asyncio
async def test_windows_lazy_cairosvg_missing_dll_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ImageDamageSpecialist must import and process SVGs offline without libcairo-2.dll."""
    from vericlaim.specialists import image_specialist

    monkeypatch.setitem(sys.modules, "cairosvg", None)
    reloaded = importlib.reload(image_specialist)
    svg_p = tmp_path / "damage.svg"
    svg_p.write_text(
        '<svg width="200" height="120" xmlns="http://www.w3.org/2000/svg">'
        '<text x="10" y="20">dommage choc portiere avant gauche</text>'
        '<rect x="10" y="30" width="80" height="40" fill="#dc4b4b"/></svg>',
        encoding="utf-8",
    )
    bundle = ClaimBundle(
        claim_id="CLM-WIN-SVG",
        estimated_amount_eur=1200.0,
        incident=IncidentInfo(date="2026-10-10", incident_type="collision"),
        policy=PolicyInfo(policy_id="POL-W", coverage=["collision_damage"]),
        attachments=[AttachmentRef(declared_type="image", path=svg_p, label="damage.svg")],
    )
    res = await reloaded.ImageDamageSpecialist(_offline_client()).extract(bundle)
    assert not res.error_states
    assert res.evidences[0].attributes["damage_detected"] is True


@pytest.mark.asyncio
async def test_windows_pdf_ocr_fallback_without_pdftoppm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When pdftoppm is missing on Windows, extract embedded PDF images via pypdf."""
    img_p = tmp_path / "scan_win.png"
    im = Image.new("RGB", (1200, 420), "white")
    draw = ImageDraw.Draw(im)
    ttf = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")
    font = ImageFont.truetype(str(ttf), 34) if ttf.exists() else ImageFont.load_default(size=32)
    for idx, line in enumerate(
        (
            "DEVIS GARAGE WINDOWS",
            "Montant total TTC: 1850 EUR",
            "Date du devis: 2026-10-12",
        )
    ):
        draw.text((60, 50 + idx * 90), line, fill="black", font=font)
    im.save(img_p)

    pdf_p = tmp_path / "scanned_win.pdf"
    c = canvas.Canvas(str(pdf_p))
    c.drawImage(str(img_p), 30, 420, width=480, height=170)
    c.save()

    real_run = subprocess.run

    def _no_pdftoppm(cmd: list[str], *args: object, **kwargs: object) -> object:
        if cmd and cmd[0] == "pdftoppm":
            raise FileNotFoundError("pdftoppm not installed")
        return real_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(subprocess, "run", _no_pdftoppm)

    bundle = ClaimBundle(
        claim_id="CLM-WIN-OCR",
        estimated_amount_eur=1850.0,
        incident=IncidentInfo(date="2026-10-10", incident_type="collision"),
        policy=PolicyInfo(policy_id="POL-W2", coverage=["collision_damage"]),
        attachments=[AttachmentRef(declared_type="pdf", path=pdf_p, label="scanned_win.pdf")],
    )
    res = await DocumentSpecialist(_offline_client()).extract(bundle)
    assert not res.error_states
    by_id = {e.evidence_id: e for e in res.evidences}
    assert by_id["ev-pdf-estimate-amount"].attributes["extraction_method"] == "tesseract_ocr"

    # Also verify clear RuntimeError/EXTRACTION_FAILED when Tesseract binary is absent
    def _no_tesseract(*_args: object, **_kwargs: object) -> str:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_string", _no_tesseract)
    err_res = await DocumentSpecialist(_offline_client()).extract(bundle)
    assert ErrorState.EXTRACTION_FAILED in err_res.error_states
    assert any("tesseract ocr introuvable" in n.lower() for n in err_res.notes)
