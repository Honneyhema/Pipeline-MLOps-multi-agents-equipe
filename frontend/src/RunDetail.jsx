import { useEffect, useRef, useState } from "react";
import { getJSON } from "./api";
import { StatusBadge } from "./StatusBadge";
import DecisionPanel from "./DecisionPanel";

const fmt = (v) => (typeof v === "number" ? v.toFixed(4) : (v ?? "—"));
const when = (iso) => (iso ? new Date(iso).toLocaleString("fr-FR") : "—");

const STEPS = [
  { key: "data", label: "Data" },
  { key: "training", label: "Training" },
  { key: "qa", label: "QA" },
  { key: "gate", label: "Gate" },
  { key: "approval", label: "Approbation" },
  { key: "release", label: "Release" },
];

function StepProgress({ state }) {
  if (!state) return null;
  const completedKeys = new Set();
  if (state.data) completedKeys.add("data");
  if (state.training) completedKeys.add("training");
  if (state.qa) completedKeys.add("qa");
  if (state.gate) completedKeys.add("gate");
  if (state.release) {
    completedKeys.add("approval");
    completedKeys.add("release");
  } else if (state.status === "SUCCEEDED") {
    completedKeys.add("approval");
    completedKeys.add("release");
  }

  const activeStep = String(state.current_step || "").toLowerCase();
  const ratio = Math.round((completedKeys.size / STEPS.length) * 100);

  return (
    <section className="card progress-card">
      <div className="progress-head">
        <span>Progression du pipeline</span>
        <strong>{ratio}%</strong>
      </div>
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${ratio}%` }} />
      </div>
      <div className="steps-grid">
        {STEPS.map((step) => {
          const isDone = completedKeys.has(step.key);
          const isWaiting = step.key === "approval" && state.status === "WAITING_APPROVAL";
          const isCurrent = activeStep.includes(step.key) && !isDone;
          const cls = isDone
            ? "step-chip done"
            : isWaiting
              ? "step-chip waiting"
              : isCurrent
                ? "step-chip active"
                : "step-chip";
          return (
            <span key={step.key} className={cls}>
              {isDone ? "✓ " : isWaiting ? "⏳ " : ""}
              {step.label}
            </span>
          );
        })}
      </div>
    </section>
  );
}

function Section({ title, children }) {
  return (
    <section className="card">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function GateSection({ gate }) {
  if (!gate) return null;
  return (
    <Section title="Quality gate">
      <p>
        Décision :{" "}
        <span className={`pill pill-gate-${gate.decision}`}>{gate.decision}</span>
      </p>
      <ul className="reasons">
        {(gate.reasons ?? []).map((r, i) => (
          <li key={i} className={r.startsWith("OK") ? "ok" : "ko"}>
            {r}
          </li>
        ))}
      </ul>
    </Section>
  );
}

function QASection({ qa }) {
  if (!qa?.metrics) return null;
  const names = Object.keys(qa.metrics);
  return (
    <Section title={`Contrôle qualité (métrique principale : ${qa.primary_metric})`}>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Métrique</th>
              <th>Modèle</th>
              <th>Modèle trivial</th>
              <th>Production</th>
            </tr>
          </thead>
          <tbody>
            {names.map((n) => (
              <tr key={n}>
                <td className="mono">{n}</td>
                <td>{fmt(qa.metrics[n])}</td>
                <td>{fmt(qa.dummy_metrics?.[n])}</td>
                <td>{fmt(qa.production_metrics?.[n])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

function TrainingSection({ training }) {
  if (!training?.results) return null;
  return (
    <Section title={`Entraînement (mode : ${training.mode_used ?? "?"})`}>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Candidat</th>
              <th>Score (CV)</th>
              <th>Écart-type</th>
              <th>Temps (s)</th>
            </tr>
          </thead>
          <tbody>
            {training.results.map((r) => (
              <tr
                key={r.name}
                className={r.name === training.best?.name ? "best" : ""}
              >
                <td>
                  <strong>{r.name}</strong>
                  {r.name === training.best?.name ? " ★" : ""}
                </td>
                <td>{fmt(r.cv_mean)}</td>
                <td>{fmt(r.cv_std)}</td>
                <td>{fmt(r.fit_seconds)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

function DataSection({ data }) {
  if (!data) return null;
  return (
    <Section title="Données">
      <p>
        Tâche détectée : <strong>{data.task_type}</strong> · cible :{" "}
        <strong>{data.target}</strong> · lignes : {data.n_rows_raw} →{" "}
        {data.n_rows_clean}
      </p>
      {data.dropped_columns?.length > 0 && (
        <p>Colonnes retirées : {data.dropped_columns.join(", ")}</p>
      )}
      {(data.warnings ?? []).map((w, i) => (
        <p key={i} className="warn">⚠ {w}</p>
      ))}
    </Section>
  );
}

function ReleaseSection({ release, approval }) {
  return (
    <>
      {approval?.status && (
        <Section title="Approbation humaine">
          <p>
            <strong>{approval.status}</strong> par <strong>{approval.by ?? "—"}</strong> le{" "}
            {when(approval.at)}
          </p>
          {approval.comment && <p>« {approval.comment} »</p>}
        </Section>
      )}
      {release && (
        <Section title="Déploiement">
          <p>
            Version : <strong>{release.model_version}</strong> · image :{" "}
            <span className="mono">{release.image ?? "—"}</span>
          </p>
          <p>
            Test de fumée :{" "}
            {release.smoke_test_ok || release.smoke_test ? "réussi ✓" : "non vérifié"}
            {release.rolled_back ? " · retour arrière effectué" : ""}
          </p>
        </Section>
      )}
    </>
  );
}

function Timeline({ decisions }) {
  if (!decisions?.length) return null;
  return (
    <Section title="Décisions des agents (heure locale)">
      <ul className="timeline">
        {decisions.map((d, i) => (
          <li key={i}>
            <span className="mono">{when(d.ts)}</span> ·{" "}
            <strong>{d.agent}</strong> / {d.step} : {d.decision}
            <br />
            <small>{d.rationale}</small>
          </li>
        ))}
      </ul>
    </Section>
  );
}

export default function RunDetail({ runId, onBack }) {
  const [state, setState] = useState(null);
  const [approval, setApproval] = useState(null);
  const [error, setError] = useState(null);
  const [reload, setReload] = useState(0);
  const watchUntil = useRef(0);

  useEffect(() => {
    let stop = false;
    let timer;
    async function load() {
      try {
        const d = await getJSON(`/api/runs/${runId}`);
        if (stop) return;
        const s = d.state ?? d;
        setState(s);
        setApproval(d.approval ?? null);
        setError(null);
        if (s.status === "RUNNING" || Date.now() < watchUntil.current) {
          timer = setTimeout(load, 2000);
        }
      } catch (e) {
        if (!stop) setError(e.message);
      }
    }
    load();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [runId, reload]);

  function afterDecision() {
    watchUntil.current = Date.now() + 20000;
    setReload((n) => n + 1);
  }

  return (
    <div>
      <button type="button" className="back-btn" onClick={onBack}>
        ← Retour aux exécutions
      </button>

      {error && <p className="error">Erreur : {error}</p>}
      {!state && !error && <p className="muted">Chargement du run…</p>}

      {state && (
        <>
          <div className="run-header">
            <div>
              <h2>
                {state.dataset_name}{" "}
                <small className="muted">v{state.dataset_version ?? 1}</small>
              </h2>
              <p className="mono muted">{runId}</p>
            </div>
            <StatusBadge status={state.status} />
          </div>

          {state.error && <p className="error">{state.error}</p>}

          <StepProgress state={state} />

          {state.status === "WAITING_APPROVAL" && (
            <DecisionPanel runId={runId} gate={state.gate} onDone={afterDecision} />
          )}

          <DataSection data={state.data} />
          <TrainingSection training={state.training} />
          <QASection qa={state.qa} />
          <GateSection gate={state.gate} />
          <ReleaseSection release={state.release} approval={approval} />
          <Timeline decisions={state.decisions} />
        </>
      )}
    </div>
  );
}
