from __future__ import annotations

import cgi
import json
import mimetypes
import subprocess
import sys
import tempfile
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

try:
    from backend.product_ocr_checker import (
        DEFAULT_OTHER_BRAND_KEYWORDS,
        DEFAULT_SONY_KEYWORDS,
        find_keyword_matches,
        load_keywords,
        normalize_text,
        read_text_from_image,
    )
    from backend.train_product_cnn import DEFAULT_MODEL_PATH, predict_image_result
    from backend.defect_detector import run_confirmed_defect_check, skipped_defect_check
    from backend.warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        detect_product_details_from_ocr,
        read_csv,
    )
except ImportError:
    from product_ocr_checker import (
        DEFAULT_OTHER_BRAND_KEYWORDS,
        DEFAULT_SONY_KEYWORDS,
        find_keyword_matches,
        load_keywords,
        normalize_text,
        read_text_from_image,
    )
    from train_product_cnn import DEFAULT_MODEL_PATH, predict_image_result
    from defect_detector import run_confirmed_defect_check, skipped_defect_check
    from warranty_claim_checker import (
        DEFAULT_PRODUCTS,
        DEFAULT_PURCHASES,
        DEFAULT_USERS,
        detect_product_details_from_ocr,
        read_csv,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
ASSETS_DIR = PROJECT_ROOT / "assets"


class ClaimApiHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request_path = unquote(urlparse(self.path).path)
        if request_path in {"/", "/index.html"}:
            self.send_file(FRONTEND_DIR / "index.html")
            return
        if request_path in {"/app.js", "/styles.css"}:
            self.send_file(FRONTEND_DIR / request_path.lstrip("/"))
            return
        if request_path.startswith("/assets/"):
            self.send_file(ASSETS_DIR / request_path.removeprefix("/assets/"))
            return
        self.send_error(404, "Not found")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/api/check-claim":
            self.send_json({"error": "Not found"}, status=404)
            return

        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                },
            )
            user_id = str(form.getvalue("user_id", "")).strip()
            purchase_id = str(form.getvalue("purchase_id", "")).strip()
            image_item = form["image"] if "image" in form else None

            if not user_id:
                self.send_json({"error": "User ID is required."}, status=400)
                return
            if not purchase_id:
                self.send_json({"error": "Purchase ID is required."}, status=400)
                return
            if image_item is None or not getattr(image_item, "filename", ""):
                self.send_json({"error": "Image is required."}, status=400)
                return

            suffix = Path(image_item.filename).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as upload:
                image_item.file.seek(0)
                upload.write(image_item.file.read())
                image_path = Path(upload.name)

            try:
                result = run_claim_pipeline(user_id=user_id, purchase_id=purchase_id, image_path=image_path)
            finally:
                image_path.unlink(missing_ok=True)

            self.send_json(result)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=500)

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        try:
            resolved_path = path.resolve(strict=True)
        except FileNotFoundError:
            self.send_error(404, "File not found")
            return

        allowed_roots = (FRONTEND_DIR.resolve(), ASSETS_DIR.resolve())
        if not any(resolved_path == root or root in resolved_path.parents for root in allowed_roots):
            self.send_error(403, "Forbidden")
            return

        content = resolved_path.read_bytes()
        content_type, _ = mimetypes.guess_type(resolved_path.name)
        self.send_response(200)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")


def run_claim_pipeline(user_id: str, purchase_id: str, image_path: Path) -> dict:
    upload_size = image_path.stat().st_size
    if upload_size == 0:
        return {"error": "Uploaded image is empty. Please choose the image again."}

    users = read_csv(DEFAULT_USERS)
    products = read_csv(DEFAULT_PRODUCTS)
    purchases = read_csv(DEFAULT_PURCHASES)

    user_matches = users[users["user_id"].str.upper() == user_id.upper()]
    if user_matches.empty:
        return {"error": f"No user record exists for {user_id}."}

    purchase_matches = purchases[purchases["purchase_id"].str.upper() == purchase_id.upper()]
    if purchase_matches.empty:
        return {"error": f"No purchase or warranty record exists for {purchase_id}."}

    if str(purchase_matches.iloc[0]["user_id"]).upper() != user_id.upper():
        return {"error": f"Purchase ID {purchase_id} does not belong to user ID {user_id}."}

    user = user_matches.iloc[0]

    ocr_text = read_ocr_text(image_path)
    detected_product_id, detected_model_name, serial_number = detect_product_details_from_ocr(
        ocr_text,
        products,
        purchases,
    )
    purchase = purchase_matches.iloc[0]
    product_matches = products[products["product_id"] == purchase["product_id"]]
    product = product_matches.iloc[0] if not product_matches.empty else None

    normalized_text = normalize_text(ocr_text)
    sony_matches = find_keyword_matches(normalized_text, load_keywords(DEFAULT_SONY_KEYWORDS))
    other_brand_matches = find_keyword_matches(
        normalized_text,
        load_keywords(DEFAULT_OTHER_BRAND_KEYWORDS),
    )

    if other_brand_matches:
        cnn_result = skipped_product_check("Other brand detected by OCR.")
    else:
        cnn_result = run_cnn_check(image_path)

    company_product_confirmed = (
        not other_brand_matches
        and (bool(sony_matches) or bool(cnn_result.get("isConfident")))
    )
    warranty_end = datetime.strptime(str(purchase["warranty_end"]), "%Y-%m-%d").date()
    days_left = (warranty_end - date.today()).days
    expected_model = str(purchase["model_name"])
    expected_product_id = str(purchase["product_id"])
    product_id_match = (
        detected_product_id is not None
        and normalize_text(detected_product_id) == normalize_text(expected_product_id)
    )
    model_match = (
        detected_model_name is not None
        and normalize_text(detected_model_name) == normalize_text(expected_model)
    )
    image_matches_user_product = product_id_match or model_match

    if other_brand_matches:
        defect_result = skipped_defect_check("Other brand detected by OCR.")
    elif not cnn_result.get("isConfident"):
        defect_result = skipped_defect_check("Product model CNN was not confirmed.")
    elif not company_product_confirmed:
        defect_result = skipped_defect_check("Company product was not confirmed.")
    elif not image_matches_user_product:
        defect_result = skipped_defect_check("Uploaded image does not match the user warranty record.")
    elif days_left < 0:
        defect_result = skipped_defect_check("Warranty is expired.")
    else:
        defect_result = run_confirmed_defect_check(image_path)

    decision = build_decision(
        ocr_text=ocr_text,
        sony_matches=sony_matches,
        other_brand_matches=other_brand_matches,
        detected_model_name=detected_model_name,
        expected_model=expected_model,
        detected_product_id=detected_product_id,
        expected_product_id=expected_product_id,
        image_matches_user_product=image_matches_user_product,
        warranty_active=days_left >= 0,
        days_left=days_left,
        cnn_result=cnn_result,
        defect_result=defect_result,
        company_product_confirmed=company_product_confirmed,
    )

    return {
        "user": series_to_dict(user),
        "purchase": series_to_dict(purchase),
        "product": series_to_dict(product) if product is not None else None,
        "decision": decision,
        "warranty": {
            "active": days_left >= 0,
            "daysLeft": days_left,
        },
        "ocr": {
            "text": ocr_text or "[no text detected]",
            "uploadedBytes": upload_size,
            "sonyMatches": sony_matches,
            "otherBrandMatches": other_brand_matches,
            "detectedProductId": detected_product_id,
            "detectedModelName": detected_model_name,
            "serialNumber": serial_number,
            "modelPipeline": (
                f"Image product matches user warranty record: {expected_model}."
                if image_matches_user_product
                else (
                    f"Image shows {detected_model_name or detected_product_id or 'unknown product'}, "
                    f"but user warranty record expects {expected_model} / {expected_product_id}."
                )
            ),
        },
        "cnn": cnn_result,
        "defect": defect_result,
        "companyProduct": {
            "confirmed": company_product_confirmed,
            "method": (
                "ocr"
                if sony_matches
                else "product_cnn"
                if cnn_result.get("isConfident")
                else None
            ),
        },
}


def read_ocr_text(image_path: Path) -> str:
    text = read_text_from_image(image_path)
    if text.strip():
        return text
    isolated_text = read_ocr_text_isolated(image_path)
    return isolated_text or text


def read_ocr_text_isolated(image_path: Path) -> str:
    code = (
        "from pathlib import Path; "
        "from backend.product_ocr_checker import read_text_from_image; "
        f"print(read_text_from_image(Path({str(image_path)!r})))"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""

    if completed.returncode != 0:
        return ""

    lines = [
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip()
        and not line.startswith("Using CPU.")
        and not line.startswith("Note:")
        and not line.startswith("EasyOCR/")
        and not line.startswith("Tesseract OCR fallback")
    ]
    return " ".join(dict.fromkeys(lines)).strip()


def skipped_product_check(reason: str) -> dict:
    return {
        "error": None,
        "skipped": True,
        "reason": reason,
        "predictedClass": None,
        "confidence": None,
        "unknownThreshold": 0.60,
        "isConfident": False,
        "topPredictions": [],
    }


def run_cnn_check(image_path: Path) -> dict:
    try:
        return predict_image_result(
            DEFAULT_MODEL_PATH,
            image_path,
            image_size=224,
            unknown_threshold=0.60,
        )
    except Exception as exc:
        return {
            "error": str(exc),
            "predictedClass": None,
            "confidence": None,
            "isConfident": False,
            "topPredictions": [],
        }


def build_decision(
    ocr_text: str,
    sony_matches: list[str],
    other_brand_matches: list[str],
    detected_model_name: str | None,
    expected_model: str,
    detected_product_id: str | None,
    expected_product_id: str,
    image_matches_user_product: bool,
    warranty_active: bool,
    days_left: int,
    cnn_result: dict,
    defect_result: dict,
    company_product_confirmed: bool,
) -> dict:
    if other_brand_matches:
        return {
            "status": "not_company",
            "approved": False,
            "title": "Not our company product",
            "message": f"Detected other brand keyword(s): {', '.join(other_brand_matches)}.",
        }

    if not ocr_text.strip() and not company_product_confirmed:
        return {
            "status": "ocr_unreadable",
            "approved": False,
            "title": "OCR text not detected",
            "message": "Please upload a clearer product label image with Sony, Bravia, model, or serial text visible.",
        }

    if not sony_matches and not company_product_confirmed:
        return {
            "status": "not_company",
            "approved": False,
            "title": "Not our company product",
            "message": "OCR did not detect Sony or Bravia text in the uploaded image.",
        }

    if not image_matches_user_product:
        detected = detected_model_name or detected_product_id or "unknown product"
        return {
            "status": "not_user_product",
            "approved": False,
            "title": "Not your product",
            "message": f"Uploaded image shows {detected}, but this user record expects {expected_model} / {expected_product_id}.",
        }

    if not warranty_active:
        return {
            "status": "warranty_expired",
            "approved": False,
            "title": "Warranty expired",
            "message": f"Product matched, but warranty expired {abs(days_left)} day(s) ago.",
        }

    if cnn_result.get("error"):
        return {
            "status": "product_cnn_unavailable",
            "approved": False,
            "title": "Product CNN unavailable",
            "message": f"Product model CNN could not run: {cnn_result.get('error')}",
        }

    if not cnn_result.get("isConfident"):
        return {
            "status": "product_model_not_confirmed",
            "approved": False,
            "title": "Product model not confirmed",
            "message": "Warranty record matched, but the product CNN was not confident enough to confirm the model.",
        }

    if defect_result.get("error"):
        return {
            "status": "defect_cnn_unavailable",
            "approved": False,
            "title": "Defect CNN unavailable",
            "message": f"Product model confirmed, but defect CNN could not run: {defect_result.get('error')}",
        }

    if defect_result.get("skipped"):
        return {
            "status": "defect_check_skipped",
            "approved": False,
            "title": "Defect check skipped",
            "message": defect_result.get("reason") or "Defect CNN was not run.",
        }

    if not defect_result.get("isConfident"):
        return {
            "status": "defect_not_confirmed",
            "approved": False,
            "title": "Defect not confirmed",
            "message": "Product model confirmed, but the defect CNN was not confident enough.",
        }

    if not defect_result.get("isDefective"):
        return {
            "status": "no_defect_detected",
            "approved": False,
            "title": "No defect detected",
            "message": "Product model and warranty matched, but the defect CNN classified the image as non-defective.",
        }

    return {
        "status": "approved_for_review",
        "approved": True,
        "title": "Defect detected",
        "message": f"Product, warranty, and defect checks passed. {days_left} day(s) left.",
    }


def series_to_dict(row) -> dict:
    return {key: "" if value != value else value for key, value in row.to_dict().items()}


def main() -> None:
    server = ThreadingHTTPServer(("localhost", 5000), ClaimApiHandler)
    print("Warranty claim app running at http://localhost:5000")
    server.serve_forever()


if __name__ == "__main__":
    main()
