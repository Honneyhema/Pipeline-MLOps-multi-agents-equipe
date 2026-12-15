import { useEffect, useState } from "react";
import { getJSON, postJSON } from "./api";
import "./ModelTest.css";

// Le schéma peut s'appeler features / columns / input_columns ;
// chaque colonne est soit un texte, soit un objet {name, type}.
function extractColumns(schema) {
  const raw = schema?.features ?? schema?.columns ?? schema?.input_columns ?? [];
  return raw
    .map((c) =>
      typeof c === "string"
        ? { name: c, type: "" }
        : { name: c.name ?? c.column, type: String(c.type ?? c.dtype ?? "") },
    )
    .filter((c) => c.name);
}

const isNumeric = (type) => /int|float|number|numeric|double/i.test(type);

export default function ModelTest() {
  const [health, setHealth] = useState(null);
  const [schema, setSchema] = useState(null);
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let stop = false;
    async function load() {
      try {
        const [h, s] = await Promise.all([
          getJSON("/api/model/health"),
          getJSON("/api/model/schema"),
        ]);
        if (!stop) {
          setHealth(h);
          setSchema(s);
        }
      } catch (e) {
        if (!stop) setError(e.message);
      }
    }
    load();
    return () => {
      stop = true;
    };
  }, []);

  const columns = extractColumns(schema);

  async function predict() {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const record = {};
      for (const c of columns) {
        const v = values[c.name];
        if (v === undefined || v === "") record[c.name] = null;
        else record[c.name] = isNumeric(c.type) ? Number(v) : v;
      }
      setResult(await postJSON("/api/model/predict", { records: [record] }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const prediction = result?.predictions?.[0];
  const probas = result?.probabilities?.[0];

  return (
    <div className="modeltest">
      <h2>Tester le modèle déployé</h2>
      {error && <p className="error">{error}</p>}

      {health && (
        <p>
          Modèle en ligne : <span className="mono">{health.model_uri}</span>
        </p>
      )}

      {schema && columns.length === 0 && (
        <>
          <p className="warn">
            Je n’ai pas trouvé la liste des colonnes dans la réponse. Envoie
            ce texte à l’assistant :
          </p>
          <pre>{JSON.stringify(schema, null, 2)}</pre>
        </>
      )}

      {columns.length > 0 && (
        <>
          <p className="hint">
            {columns.length} colonnes attendues. Une case laissée vide est
            envoyée comme valeur manquante.
          </p>
          <div className="grid">
            {columns.map((c) => (
              <div key={c.name}>
                <label htmlFor={`f-${c.name}`}>
                  {c.name} {c.type && <small>({c.type})</small>}
                </label>
                <input
                  id={`f-${c.name}`}
                  type={isNumeric(c.type) ? "number" : "text"}
                  step="any"
                  value={values[c.name] ?? ""}
                  onChange={(e) =>
                    setValues({ ...values, [c.name]: e.target.value })
                  }
                />
              </div>
            ))}
          </div>
          <button className="go" disabled={busy} onClick={predict}>
            {busy ? "Calcul…" : "Prédire"}
          </button>
        </>
      )}

      {prediction !== undefined && (
        <section className="card">
          <h3>Résultat</h3>
          <p className="result">
            Prédiction : <strong>{String(prediction)}</strong>
          </p>
          {Array.isArray(probas) &&
            probas.map((p, i) => (
              <div className="bar" key={i}>
                <span>classe {i} : </span>
                <span className="track">
                  <span className="fill" style={{ width: `${p * 100}%` }} />
                </span>
                <span>{(p * 100).toFixed(1)} %</span>
              </div>
            ))}
        </section>
      )}
    </div>
  );
}