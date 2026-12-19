const form = document.getElementById("generate-form");
const promptField = document.getElementById("prompt");
const clearButton = document.getElementById("clear-button");
const generateButton = document.getElementById("generate-button");
const generateLabel = document.getElementById("generate-label");
const generateIcon = document.getElementById("generate-icon");
const copyButton = document.getElementById("copy-button");
const responseWindow = document.getElementById("response-window");
const output = document.getElementById("output");
const ttft = document.getElementById("ttft");
const tpot = document.getElementById("tpot");
const totalTime = document.getElementById("total-time");
const outputTokens = document.getElementById("output-tokens");
const status = document.getElementById("status");
const error = document.getElementById("error");
let responseText = "";
let activeRequest = null;

function renderOutput(text, state) {
  const previousTop = responseWindow.scrollTop;
  const bottom = responseWindow.scrollHeight - responseWindow.clientHeight;
  const follow = bottom - previousTop <= 24;

  output.dataset.state = state;
  output.textContent = text;
  responseWindow.scrollTop = follow ? responseWindow.scrollHeight : previousTop;
}

function formatTime(milliseconds) {
  if (milliseconds == null) return "—";
  return milliseconds < 1000
    ? Math.round(milliseconds) + " ms"
    : (milliseconds / 1000).toFixed(2) + " s";
}

function resetResponse(text, state) {
  responseText = "";
  error.hidden = true;
  copyButton.disabled = true;
  copyButton.textContent = "Copy";
  renderOutput(text, state);
  ttft.textContent = "—";
  tpot.textContent = "—";
  totalTime.textContent = "—";
  outputTokens.textContent = "—";
}

function clearForm() {
  form.reset();
  promptField.setCustomValidity("");
  resetResponse("Waiting for a prompt", "empty");
  status.textContent = "Prompt and response cleared.";
  promptField.focus();
}

async function readGeneration(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let completed;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;

      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf("\n\n");
        if (!frame.startsWith("data: ")) continue;

        const event = JSON.parse(frame.slice(6));
        if (event.error) throw new Error(event.error);
        if (event.ttft_ms != null) ttft.textContent = formatTime(event.ttft_ms);
        if (event.done) {
          completed = event;
        } else if (event.text != null || event.delta != null) {
          responseText = event.text ?? (responseText + event.delta);
          renderOutput(responseText, "streaming");
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }

  if (!completed) throw new Error("The connection closed before generation completed.");
  return completed;
}

promptField.addEventListener("input", () => {
  promptField.setCustomValidity("");
});

promptField.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (!activeRequest) form.requestSubmit();
  }
});

generateButton.addEventListener("click", () => {
  if (activeRequest) {
    generateButton.disabled = true;
    activeRequest.controller.abort();
  } else {
    form.requestSubmit();
  }
});

clearButton.addEventListener("click", () => {
  if (activeRequest) {
    activeRequest.clearOnFinish = true;
    generateButton.disabled = true;
    activeRequest.controller.abort();
  } else {
    clearForm();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (activeRequest) return;
  if (!promptField.value.trim()) {
    promptField.setCustomValidity("Enter a prompt.");
    promptField.reportValidity();
    return;
  }

  const controller = new AbortController();
  const request = { controller, clearOnFinish: false };
  activeRequest = request;
  generateLabel.textContent = "Stop";
  generateIcon.hidden = true;
  resetResponse("Waiting for the first text…", "pending");
  status.textContent = "Generating…";

  try {
    const response = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ prompt: promptField.value }),
      signal: controller.signal,
    });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      const message = Array.isArray(result.detail) ? result.detail[0]?.msg : result.detail;
      throw new Error(message || "Generation failed. Try again.");
    }

    const result = await readGeneration(response);
    responseText = result.text;
    renderOutput(responseText || "The model returned an empty response.", responseText ? "complete" : "empty");
    tpot.textContent = result.tpot_ms == null ? "—" : result.tpot_ms.toFixed(1) + " ms/tok";
    totalTime.textContent = formatTime(result.total_ms);
    outputTokens.textContent = result.output_tokens;
    status.textContent = "Generation complete.";
    copyButton.disabled = !responseText;
  } catch (failure) {
    if (controller.signal.aborted) {
      renderOutput(responseText || "Generation stopped.", responseText ? "complete" : "empty");
      status.textContent = "Generation stopped.";
    } else {
      error.textContent = failure.message;
      error.hidden = false;
      renderOutput(responseText || "Waiting for a prompt", responseText ? "complete" : "empty");
      status.textContent = "";
    }
    copyButton.disabled = !responseText;
  } finally {
    activeRequest = null;
    generateButton.disabled = false;
    generateLabel.textContent = "Generate";
    generateIcon.hidden = false;
    if (request.clearOnFinish) clearForm();
  }
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(responseText);
    copyButton.textContent = "Copied";
    status.textContent = "Response copied.";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(output);
    selection.removeAllRanges();
    selection.addRange(range);
    copyButton.textContent = "Text selected";
    status.textContent = "Response selected. Use your device's copy command.";
  }
});
