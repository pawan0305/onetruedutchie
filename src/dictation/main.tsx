import React from "react";
import ReactDOM from "react-dom/client";
import { DictationPill } from "./DictationPill";
import "./dictation.css";

ReactDOM.createRoot(document.getElementById("dictation-root") as HTMLElement).render(
  <React.StrictMode>
    <DictationPill />
  </React.StrictMode>,
);
