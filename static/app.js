const form = document.querySelector("#chat-form");
const textarea = document.querySelector("#question");
const messages = document.querySelector("#messages");
const sendButton = document.querySelector("#send-button");
const statusPill = document.querySelector("#status");
const examples = document.querySelectorAll(".examples button");

function setStatus(text) {
  statusPill.textContent = text;
}

function scrollToBottom() {
  messages.scrollTop = messages.scrollHeight;
}

function addMessage(role, text) {
  const article = document.createElement("article");
  article.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "You" : "EMP";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  article.append(avatar, bubble);
  messages.append(article);
  scrollToBottom();
}

async function askQuestion(question) {
  addMessage("user", question);
  setStatus("Thinking");
  sendButton.disabled = true;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "The request failed.");
    }

    addMessage("assistant", payload.answer);
    setStatus("Ready");
  } catch (error) {
    addMessage("assistant", `Sorry, something went wrong: ${error.message}`);
    setStatus("Error");
  } finally {
    sendButton.disabled = false;
    textarea.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = textarea.value.trim();
  if (!question) return;

  textarea.value = "";
  askQuestion(question);
});

textarea.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

examples.forEach((button) => {
  button.addEventListener("click", () => {
    textarea.value = button.textContent;
    textarea.focus();
  });
});
