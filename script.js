const API_URL = "http://127.0.0.1:5000/predict";

const form = document.getElementById("predictForm");
const dynamicFields = document.getElementById("dynamicFields");
const submitBtn = document.getElementById("submitBtn");
const mainTitle = document.getElementById("mainTitle");

const featureOrder = [
  "duration",
  "protocol_type",
  "service",
  "flag",
  "src_bytes",
  "dst_bytes",
  "land",
  "wrong_fragment",
  "urgent",
  "hot",
  "num_failed_logins",
  "logged_in",
  "num_compromised",
  "root_shell",
  "su_attempted",
  "num_root",
  "num_file_creations",
  "num_shells",
  "num_access_files",
  "num_outbound_cmds",
  "is_host_login",
  "is_guest_login",
  "count",
  "srv_count",
  "serror_rate",
  "srv_serror_rate",
  "rerror_rate",
  "srv_rerror_rate",
  "same_srv_rate",
  "diff_srv_rate",
  "srv_diff_host_rate",
  "dst_host_count",
  "dst_host_srv_count",
  "dst_host_same_srv_rate",
  "dst_host_diff_srv_rate",
  "dst_host_same_src_port_rate",
  "dst_host_srv_diff_host_rate",
  "dst_host_serror_rate",
  "dst_host_srv_serror_rate",
  "dst_host_rerror_rate",
  "dst_host_srv_rerror_rate"
];

const categoricalOptions = {
  protocol_type: ["tcp", "udp", "icmp"],
  service: [
    "http",
    "ftp",
    "smtp",
    "domain_u",
    "private",
    "telnet",
    "ecr_i",
    "ftp_data",
    "eco_i",
    "other"
  ],
  flag: ["SF", "S0", "REJ", "RSTR", "S3", "S1", "S2", "RSTO", "RSTOS0", "SH"]
};

const rateFields = new Set([
  "serror_rate",
  "srv_serror_rate",
  "rerror_rate",
  "srv_rerror_rate",
  "same_srv_rate",
  "diff_srv_rate",
  "srv_diff_host_rate",
  "dst_host_same_srv_rate",
  "dst_host_diff_srv_rate",
  "dst_host_same_src_port_rate",
  "dst_host_srv_diff_host_rate",
  "dst_host_serror_rate",
  "dst_host_srv_serror_rate",
  "dst_host_rerror_rate",
  "dst_host_srv_rerror_rate"
]);

function createField(featureName) {
  const label = document.createElement("label");
  const text = document.createElement("span");
  text.textContent = featureName;
  label.appendChild(text);

  if (categoricalOptions[featureName]) {
    const select = document.createElement("select");
    select.name = featureName;
    select.required = true;
    categoricalOptions[featureName].forEach((optionValue) => {
      const option = document.createElement("option");
      option.value = optionValue;
      option.textContent = optionValue;
      select.appendChild(option);
    });
    label.appendChild(select);
  } else {
    const input = document.createElement("input");
    input.type = "number";
    input.name = featureName;
    input.required = true;
    input.step = rateFields.has(featureName) ? "any" : "1";
    input.min = "0";
    input.value = "0";
    label.appendChild(input);
  }

  dynamicFields.appendChild(label);
}

function buildDynamicForm() {
  featureOrder.forEach((feature) => createField(feature));
}

function getPayload() {
  const formData = new FormData(form);
  const payload = {};

  featureOrder.forEach((field) => {
    const value = formData.get(field);
    if (categoricalOptions[field]) {
      payload[field] = String(value).trim();
    } else {
      payload[field] = Number(value);
    }
  });

  return payload;
}

function runTitleTypingEffect() {
  if (!mainTitle) {
    return;
  }

  const fullText = mainTitle.dataset.text || mainTitle.textContent || "";
  if (!fullText) {
    return;
  }

  mainTitle.classList.add("typing");
  mainTitle.textContent = "";

  let index = 0;
  const timer = setInterval(() => {
    mainTitle.textContent += fullText[index];
    index += 1;

    if (index >= fullText.length) {
      clearInterval(timer);
      setTimeout(() => mainTitle.classList.remove("typing"), 700);
    }
  }, 45);
}

runTitleTypingEffect();
buildDynamicForm();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submitBtn.disabled = true;

  try {
    const payload = getPayload();
    localStorage.setItem("ids_input_payload", JSON.stringify(payload));

    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      const errorMessage = data.error || "Prediction failed on server.";
      throw new Error(errorMessage);
    }

    const prediction = String(data.prediction || "").trim();
    localStorage.setItem("ids_prediction", prediction);
    localStorage.setItem("ids_prediction_time", new Date().toISOString());
    window.location.href = "result.html";
  } catch (error) {
    localStorage.setItem(
      "ids_prediction_error",
      `Unable to analyze traffic. ${error.message || "API is not reachable."}`
    );
    window.location.href = "result.html";
  } finally {
    submitBtn.disabled = false;
  }
});
