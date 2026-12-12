import { useState } from "react";
import { postForm, postJSON } from "./api";
import "./NewDataset.css";

const TASKS = [
  ["auto", "Automatique (recommandé)"],
  ["binary", "Classification binaire"],
  ["multiclass", "Classification multiclasse"],
  ["regression", "Régression"],
];

function slugify(filename) {
  const base = filename.replace(/\.[^.]+$/, "").toLowerCase();
  const slug = base.replace(/[^a-z0-9_-]+/g, "_").replace(/^[^a-z0-9]+/, "");
  return slug.slice(0, 48);
}

export default function NewDataset({ onStarted }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [name, setName] = useState("");
  const [target, setTarget] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [task, setTask] = useState("auto");
  const [sensitive, setSensitive] = useState([]);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  async function runPreview(f, chosenTarget) {
    const form = new FormData();
    form.append("file", f);
    if (chosenTarget) form.append("target", chosenTarget);
    return postForm("/api/datasets/preview", form);
  }

  async function onFile(e) {
    const f = e.target.files?.[0];
    setPreview(null);
    setError(null);
    setConfirmed(false);
    setSensitive([]);
    if (!f) return;
    setFile(f);
    setName(slugify(f.name));
    setBusy(true);
    try {
      const p = await runPreview(f, null);
      setPreview(p);
      setTarget(p.proposed_target);
    } catch (err) {
      setFile(null);
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function onTargetChange(value) {
    setTarget(value);
    setConfirmed(false);
    setSensitive((s) => s.filter((c) => c !== value));
    setBusy(true);
    setError(null);
    try {
      // Nouvel aperçu : la tâche détectée dépend de la cible choisie
      const p = await runPreview(file, value);
      setPreview(p);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  function toggleSensitive(col) {
    setSensitive((s) => (s.includes(col) ? s.filter((c) => c !== col) : [...s, col]));
  }

  const needsConfirm = preview?.target_is_proposal && target === preview?.proposed_target;
  const canLaunch =
    preview && name.trim() && target && (!needsConfirm || confirmed) && !busy;

  async function launch() {
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("name", name.trim());
      form.append("target", target);
      form.append("task", task);
      form.append("sensitive_features", sensitive.join(","));
      const dataset = await postForm("/api/datasets", form);
      const run = await postJSON("/api/runs", {
        dataset: dataset.name,
        version: dataset.version,
        mode: "rules",
      });
      onStarted(run.run_id);
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  }

  return (
    <div className="upload">
      <h2>Nouveau dataset</h2>
      <p>
        Dépose un fichier CSV (classification binaire, multiclasse ou
        régression). Le pipeline détecte la tâche, nettoie, entraîne, contrôle,
        puis attend ton approbation avant de déployer.
      </p>

      <label htmlFor="csv">Fichier CSV</label>
      <input id="csv" type="file" accept=".csv,text/csv" onChange={onFile} />

      {busy && !preview && <p>Lecture du fichier…</p>}
      {error && <p className="error">{error}</p>}

      {preview && (
        <>
          <section className="card">
            <h3>Aperçu</h3>
            <p>
              {preview.rows} lignes · {preview.columns.length} colonnes ·
              séparateur « {preview.delimiter} » · encodage {preview.encoding}
            </p>
            {preview.warnings.map((w, i) => (
              <p key={i} className="warn">⚠ {w}</p>
            ))}
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {preview.columns.map((c) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.sample.map((row, i) => (
                    <tr key={i}>
                      {preview.columns.map((c) => (
                        <td key={c}>{String(row[c] ?? "")}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <label htmlFor="name">Nom du dataset</label>
          <input
            id="name"
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value.toLowerCase())}
          />
          <p className="hint">
            Minuscules, chiffres, « - » ou « _ ». Si le nom existe déjà, une
            nouvelle version est créée.
          </p>

          <label htmlFor="target">Colonne à prédire (cible)</label>
          <select
            id="target"
            value={target}
            onChange={(e) => onTargetChange(e.target.value)}
          >
            {preview.columns.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
          {needsConfirm && (
            <p>
              <label style={{ fontWeight: "normal" }}>
                <input
                  type="checkbox"
                  checked={confirmed}
                  onChange={(e) => setConfirmed(e.target.checked)}
                />{" "}
                Aucune cible n’était indiquée : je confirme que «{" "}
                {preview.proposed_target} » est bien la colonne à prédire.
              </label>
            </p>
          )}
          <p>
            Tâche détectée : <strong>{preview.detected_task ?? "indéterminée"}</strong>
          </p>

          <label htmlFor="task">Type de tâche</label>
          <select id="task" value={task} onChange={(e) => setTask(e.target.value)}>
            {TASKS.map(([v, label]) => (
              <option key={v} value={v}>
                {label}
              </option>
            ))}
          </select>

          <label>Colonnes sensibles (optionnel)</label>
          <p className="hint">
            Par exemple sexe ou origine : active le test d’équité du contrôle
            qualité.
          </p>
          <div className="checks">
            {preview.columns
              .filter((c) => c !== target)
              .map((c) => (
                <label key={c}>
                  <input
                    type="checkbox"
                    checked={sensitive.includes(c)}
                    onChange={() => toggleSensitive(c)}
                  />{" "}
                  {c}
                </label>
              ))}
          </div>

          <button className="launch" disabled={!canLaunch} onClick={launch}>
            {busy ? "Envoi…" : "Déposer et lancer le pipeline"}
          </button>
        </>
      )}
    </div>
  );
}