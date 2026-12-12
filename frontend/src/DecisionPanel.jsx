import { useState } from "react";
import { postJSON } from "./api";
import "./DecisionPanel.css";

export default function DecisionPanel({ runId, gate, onDone }) {
  const [by, setBy] = useState("");
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const ready = by.trim() !== "" && comment.trim() !== "";

  async function send(status) {
    if (status === "approved") {
      const ok = window.confirm(
        "Approuver va lancer le déploiement et REMPLACER le modèle actuellement " +
          "en ligne dans Kubernetes. Continuer ?",
      );
      if (!ok) return;
    }
    setBusy(true);
    setError(null);
    try {
      await postJSON(`/api/runs/${runId}/decision`, {
        status,
        by: by.trim(),
        comment: comment.trim(),
      });
      onDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="decision">
      <h3>Décision humaine requise</h3>
      <p>
        Le quality gate a répondu : <strong>{gate?.decision ?? "?"}</strong>.
        Le modèle n’est déployé qu’après ton approbation.
      </p>
      <label htmlFor="by">Ton nom</label>
      <input id="by" value={by} onChange={(e) => setBy(e.target.value)} />
      <label htmlFor="comment">Commentaire (obligatoire)</label>
      <textarea
        id="comment"
        rows={3}
        value={comment}
        onChange={(e) => setComment(e.target.value)}
      />
      {error && <p className="error">{error}</p>}
      <div className="actions">
        <button
          className="approve"
          disabled={!ready || busy}
          onClick={() => send("approved")}
        >
          Approuver et déployer
        </button>
        <button
          className="reject"
          disabled={!ready || busy}
          onClick={() => send("rejected")}
        >
          Refuser
        </button>
      </div>
    </section>
  );
}