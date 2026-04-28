import { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);

  const uploadFile = async () => {
    if (!file) return alert("Select a file");

    const formData = new FormData();
    formData.append("file", file);

    try {
      setLoading(true);
      const res = await axios.post("http://127.0.0.1:8000/upload", formData);
      alert(res.data.message);
    } catch {
      alert("Upload failed");
    } finally {
      setLoading(false);
    }
  };

  const loadDocs = async () => {
    try {
      setLoading(true);
      const res = await axios.post("http://127.0.0.1:8000/load");
      alert(res.data.message || res.data.error);
    } catch {
      alert("Load failed");
    } finally {
      setLoading(false);
    }
  };

  const askQuestion = async () => {
    if (!question) return;

    const userMsg = { role: "user", text: question };
    setMessages((prev) => [...prev, userMsg]);
    setQuestion("");

    try {
      setLoading(true);

      const res = await axios.post("http://127.0.0.1:8000/ask", {
        question,
      });

      const aiMsg = { role: "ai", text: res.data.answer };

      setMessages((prev) => [...prev, aiMsg]);
    } catch {
      alert("Error getting answer");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <div className="sidebar">
        <h2>📄 RAG Chatbot</h2>

        <input type="file" onChange={(e) => setFile(e.target.files[0])} />
        <button onClick={uploadFile}>Upload PDF</button>

        <button onClick={loadDocs}>Load Documents</button>
      </div>

      <div className="chat-container">
        <div className="chat-box">
          {messages.map((msg, i) => (
            <div
              key={i}
              className={msg.role === "user" ? "chat user" : "chat ai"}
            >
              {msg.text}
            </div>
          ))}
        </div>

        <div className="input-box">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask something..."
          />
          <button onClick={askQuestion} disabled={loading}>
            Send
          </button>
        </div>
      </div>
    </div>
  );
}

export default App;