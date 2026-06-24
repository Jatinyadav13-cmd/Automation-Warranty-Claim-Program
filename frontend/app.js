const fileInput = document.getElementById("claimImage");
const previewImage = document.getElementById("previewImage");
const uploadEmpty = document.getElementById("uploadEmpty");
const checkClaim = document.getElementById("checkClaim");
const userId = document.getElementById("userId");
const purchaseId = document.getElementById("purchaseId");
const resultState = document.getElementById("resultState");
const resultDetails = document.getElementById("resultDetails");
const resultUser = document.getElementById("resultUser");
const customerName = document.getElementById("customerName");
const customerEmail = document.getElementById("customerEmail");
const customerPhone = document.getElementById("customerPhone");
const productId = document.getElementById("productId");
const modelName = document.getElementById("modelName");
const category = document.getElementById("category");
const purchaseDate = document.getElementById("purchaseDate");
const warrantyEnd = document.getElementById("warrantyEnd");
const warrantyPeriod = document.getElementById("warrantyPeriod");
const ocrSummary = document.getElementById("ocrSummary");
const decisionBanner = document.getElementById("decisionBanner");
const navItems = document.querySelectorAll(".nav-item");
const pageViews = document.querySelectorAll(".page-view");
const ocrPageState = document.getElementById("ocrPageState");
const warrantyPageState = document.getElementById("warrantyPageState");
const historyPageState = document.getElementById("historyPageState");

let latestVerification = null;
const claimHistory = [];

navItems.forEach((item) => {
  item.addEventListener("click", () => showPage(item.dataset.pageTarget));
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (!file) return;

  previewImage.src = URL.createObjectURL(file);
  previewImage.hidden = false;
  uploadEmpty.hidden = true;
});

checkClaim.addEventListener("click", async () => {
  const value = userId.value.trim().toUpperCase();
  const purchaseValue = purchaseId.value.trim().toUpperCase();
  const image = fileInput.files?.[0];

  if (!image) {
    showMessage("Image required", "Upload an image before running OCR verification.");
    return;
  }

  if (!value) {
    showMessage("User ID required", "Enter the customer user ID, for example U039.");
    return;
  }

  if (!purchaseValue) {
    showMessage("Purchase ID required", "Enter the unique purchase ID, for example P011.");
    return;
  }

  setCheckingState(true);
  showMessage(
    "Processing claim",
    "Loading OCR and CNN models. The first check can take about one minute."
  );

  try {
    const apiVerification = await requestBackendVerification(value, purchaseValue, image);
    latestVerification = apiVerification;
    claimHistory.unshift(latestVerification);
    renderClaim(latestVerification);
    renderSharedPages();
  } catch (error) {
    latestVerification = null;
    showMessage(
      "Verification failed",
      error instanceof Error ? error.message : "The backend returned an unknown error."
    );
    renderSharedPages();
  } finally {
    setCheckingState(false);
  }
});

function showPage(pageId) {
  navItems.forEach((item) => {
    item.classList.toggle("active", item.dataset.pageTarget === pageId);
  });

  pageViews.forEach((view) => {
    const active = view.id === pageId;
    view.classList.toggle("active", active);
    view.hidden = !active;
  });

  renderSharedPages();
}

function showMessage(title, message) {
  resultDetails.hidden = true;
  resultState.hidden = false;
  resultState.innerHTML = `<strong>${escapeHtml(title)}</strong><p>${escapeHtml(message)}</p>`;
}

async function requestBackendVerification(value, purchaseValue, image) {
  const formData = new FormData();
  formData.append("user_id", value);
  formData.append("purchase_id", purchaseValue);
  formData.append("image", image);

  let response;
  try {
    response = await fetch(getApiUrl(), {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Cannot connect to the backend. Start backend/api_server.py and open http://localhost:5000."
    );
  }

  const responseText = await response.text();
  let payload;
  try {
    payload = JSON.parse(responseText);
  } catch {
    throw new Error(
      `Backend returned an invalid response (HTTP ${response.status}). Open the app through http://localhost:5000.`
    );
  }

  if (!response.ok || payload.error) {
    throw new Error(payload.error || `Backend request failed (HTTP ${response.status}).`);
  }

  return {
    user: payload.user,
    purchase: payload.purchase,
    product: payload.product,
    imageName: image.name,
    imageSize: image.size,
    imageType: image.type || "image",
    checkedAt: new Date(),
    decision: payload.decision,
    warranty: payload.warranty,
    ocr: payload.ocr,
    cnn: payload.cnn,
    defect: payload.defect,
    companyProduct: payload.companyProduct,
  };
}

function getApiUrl() {
  if (window.location.protocol === "file:" || window.location.port !== "5000") {
    return "http://localhost:5000/api/check-claim";
  }
  return "/api/check-claim";
}

function setCheckingState(isChecking) {
  checkClaim.disabled = isChecking;
  checkClaim.textContent = isChecking ? "Processing OCR and CNN..." : "Run OCR Verification";
}

function renderClaim(verification) {
  const { user, purchase, product, imageName, warranty, decision } = verification;

  resultUser.textContent = user.user_id;
  customerName.textContent = user.name;
  customerEmail.textContent = user.email;
  customerPhone.textContent = user.phone;
  productId.textContent = purchase.product_id;
  modelName.textContent = purchase.model_name;
  category.textContent = product?.category ?? "-";
  purchaseDate.textContent = purchase.purchase_date;
  warrantyEnd.textContent = purchase.warranty_end;
  warrantyPeriod.textContent = product?.warranty_years ? `${product.warranty_years} year(s)` : "-";

  const approved = decision?.approved && warranty.active;
  decisionBanner.className = `decision-banner ${approved ? "active" : "expired"}`;
  decisionBanner.innerHTML = `
    <span>${escapeHtml(decision?.title ?? (approved ? "Warranty Active" : "Verification Failed"))}</span>
    <strong>${escapeHtml(decision?.message ?? "Image could not be verified against this user product.")}</strong>
  `;

  ocrSummary.innerHTML = ocrSummaryMarkup(verification, imageName);
  resultState.hidden = true;
  resultDetails.hidden = false;
}

function renderSharedPages() {
  renderOcrPage();
  renderWarrantyPage();
  renderHistoryPage();
}

function renderOcrPage() {
  if (!latestVerification) {
    ocrPageState.className = "result-state";
    ocrPageState.innerHTML = `<strong>No OCR result yet</strong><p>Run verification from Claim Intake to show OCR and model-pipeline details here.</p>`;
    return;
  }

  ocrPageState.className = "record-card";
  const approved = latestVerification.decision?.approved;
  ocrPageState.innerHTML = `
    <div class="decision-banner ${approved ? "active" : "expired"}">
      <span>${escapeHtml(latestVerification.decision?.title ?? "OCR Verification")}</span>
      <strong>${escapeHtml(latestVerification.decision?.message ?? "Image processed.")}</strong>
    </div>
    ${ocrSummaryMarkup(latestVerification, latestVerification.imageName)}
    ${recordMarkup(latestVerification)}
  `;
}

function renderWarrantyPage() {
  if (!latestVerification) {
    warrantyPageState.className = "result-state";
    warrantyPageState.innerHTML = `<strong>No user selected</strong><p>Enter a user ID in Claim Intake to load the customer, product, and warranty record.</p>`;
    return;
  }

  warrantyPageState.className = "record-card";
  warrantyPageState.innerHTML = recordMarkup(latestVerification);
}

function renderHistoryPage() {
  if (!claimHistory.length) {
    historyPageState.className = "result-state";
    historyPageState.innerHTML = `<strong>No claim history</strong><p>Completed user-ID checks will appear here.</p>`;
    return;
  }

  historyPageState.className = "history-list";
  historyPageState.innerHTML = claimHistory
    .slice(0, 8)
    .map((verification) => {
      const { user, purchase, imageName, checkedAt, decision } = verification;
      const status = decision?.title ?? "Checked";

      return `
        <article class="history-item">
          <div>
            <strong>${escapeHtml(user.user_id)} - ${escapeHtml(user.name)}</strong>
            <span>${escapeHtml(user.email)} | ${escapeHtml(user.phone)}</span>
          </div>
          <div>
            <strong>${escapeHtml(purchase.model_name)} | ${escapeHtml(status)}</strong>
            <span>${escapeHtml(imageName)} | ${formatDateTime(checkedAt)}</span>
          </div>
        </article>
      `;
    })
    .join("");
}

function recordMarkup({ user, purchase, product, warranty, decision }) {
  return `
    <div class="details-grid">
      <div>
        <span>User ID</span>
        <strong>${escapeHtml(user.user_id)}</strong>
      </div>
      <div>
        <span>Customer</span>
        <strong>${escapeHtml(user.name)}</strong>
      </div>
      <div>
        <span>Email</span>
        <strong>${escapeHtml(user.email)}</strong>
      </div>
      <div>
        <span>Phone</span>
        <strong>${escapeHtml(user.phone)}</strong>
      </div>
      <div>
        <span>Product ID</span>
        <strong>${escapeHtml(purchase.product_id)}</strong>
      </div>
      <div>
        <span>Model</span>
        <strong>${escapeHtml(purchase.model_name)}</strong>
      </div>
      <div>
        <span>Brand</span>
        <strong>${escapeHtml(product?.brand ?? "-")}</strong>
      </div>
      <div>
        <span>Category</span>
        <strong>${escapeHtml(product?.category ?? "-")}</strong>
      </div>
      <div>
        <span>Purchase Date</span>
        <strong>${escapeHtml(purchase.purchase_date)}</strong>
      </div>
      <div>
        <span>Warranty Up To</span>
        <strong>${escapeHtml(purchase.warranty_end)}</strong>
      </div>
      <div>
        <span>Warranty Period</span>
        <strong>${escapeHtml(product?.warranty_years ? `${product.warranty_years} year(s)` : "-")}</strong>
      </div>
      <div>
        <span>Status</span>
        <strong>${escapeHtml(decision?.title ?? (warranty.active ? "Warranty Active" : "Warranty Expired"))}</strong>
      </div>
    </div>
  `;
}

function ocrSummaryMarkup({ imageName, imageSize, imageType, ocr, cnn, defect, companyProduct }) {
  const isCompanyProduct = Boolean(companyProduct?.confirmed);
  const companyStatus = isCompanyProduct
    ? `Yes - confirmed by ${companyProduct.method === "ocr" ? "OCR" : "product CNN"}`
    : "No - company brand not confirmed";
  const cnnStatus = cnn?.error
    ? `CNN error: ${cnn.error}`
    : cnn?.skipped
      ? `Skipped: ${cnn.reason ?? "Not required"}`
    : cnn?.predictedClass
      ? `${cnn.predictedClass} (${formatPercent(cnn.confidence)})`
      : "-";
  const defectStatus = defect?.error
    ? `Defect CNN error: ${defect.error}`
    : defect?.skipped
      ? `Skipped: ${defect.reason ?? "Product model not confirmed"}`
    : defect?.predictedClass
      ? `${defect.predictedClass} (${formatPercent(defect.confidence)})`
      : "-";
  const defectDecision = defect?.error
    ? "Defect model not available"
    : defect?.skipped
      ? "Defect check skipped"
    : defect?.isDefective
      ? "Defect detected"
      : defect?.isConfident
        ? "No defect detected"
        : "-";
  const topPredictions = Array.isArray(cnn?.topPredictions)
    ? cnn.topPredictions.slice(0, 3).map((item) => `${item.className}: ${formatPercent(item.confidence)}`)
    : [];
  const defectTopPredictions = Array.isArray(defect?.topPredictions)
    ? defect.topPredictions.slice(0, 3).map((item) => `${item.className}: ${formatPercent(item.confidence)}`)
    : [];

  return `
    <div class="ocr-card">
      <div>
        <span>Uploaded Image</span>
        <strong>${escapeHtml(imageName)}</strong>
      </div>
      <div>
        <span>Image Type</span>
        <strong>${escapeHtml(imageType)}</strong>
      </div>
      <div>
        <span>Image Size</span>
        <strong>${formatBytes(imageSize)}</strong>
      </div>
      <div>
        <span>OCR Text</span>
        <strong>${escapeHtml(ocr.text)}</strong>
      </div>
      <div>
        <span>Detected Product ID</span>
        <strong>${escapeHtml(ocr.detectedProductId ?? "-")}</strong>
      </div>
      <div>
        <span>Detected Model</span>
        <strong>${escapeHtml(ocr.detectedModelName ?? "-")}</strong>
      </div>
      <div>
        <span>Serial Number</span>
        <strong>${escapeHtml(ocr.serialNumber ?? "-")}</strong>
      </div>
      <div>
        <span>Company Brand Keywords</span>
        <strong>${escapeHtml(formatList(ocr.sonyMatches))}</strong>
      </div>
      <div>
        <span>Other Brand Keywords</span>
        <strong>${escapeHtml(formatList(ocr.otherBrandMatches))}</strong>
      </div>
      <div>
        <span>Company Product</span>
        <strong>${escapeHtml(companyStatus)}</strong>
      </div>
      <div class="wide">
        <span>Model Pipeline Match</span>
        <strong>${escapeHtml(ocr.modelPipeline)}</strong>
      </div>
      <div>
        <span>CNN Prediction</span>
        <strong>${escapeHtml(cnnStatus)}</strong>
      </div>
      <div>
        <span>CNN Top 3</span>
        <strong>${escapeHtml(topPredictions.length ? topPredictions.join(" | ") : "-")}</strong>
      </div>
      <div>
        <span>Defect CNN</span>
        <strong>${escapeHtml(defectStatus)}</strong>
      </div>
      <div>
        <span>Defect Decision</span>
        <strong>${escapeHtml(defectDecision)}</strong>
      </div>
      <div class="wide">
        <span>Defect Top 3</span>
        <strong>${escapeHtml(defectTopPredictions.length ? defectTopPredictions.join(" | ") : "-")}</strong>
      </div>
    </div>
  `;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** index;
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatList(values) {
  return Array.isArray(values) && values.length ? values.join(", ") : "-";
}

function formatPercent(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(2)}%` : "-";
}

function formatDateTime(value) {
  return new Intl.DateTimeFormat("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(value);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
