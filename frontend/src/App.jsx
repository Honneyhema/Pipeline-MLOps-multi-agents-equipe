import { useEffect, useMemo, useState } from "react";
import { getJSON } from "./api";
import { StatusBadge } from "./StatusBadge";
import RunDetail from "./RunDetail";
import NewDataset from "./NewDataset";
import ModelTest from "./ModelTest";
import NetworkBackground from "./NetworkBackground";
import "./App.css";

const PAGE_SIZE = 5;

function getInitialTheme() {
  try {
    const saved = localStorage.getItem("mlops-theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return "dark";
}

function RunList({ onOpen }) {
  const [runs, setRuns] = useState([]);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [gateFilter, setGateFilter] = useState("all");
  const [page, setPage] = useState(1);
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    let stop = false;
    async function load() {
      try {
        const data = await getJSON("/api/runs");
        if (!stop) {
          setRuns(Array.isArray(data) ? data : (data.runs ?? []));
          setError(null);
        }
      } catch (e) {
        if (!stop) setError(e.message);
      } finally {
        if (!stop) setLoading(false);
      }
    }
    load();
    const timer = setInterval(load, 5000);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, []);

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs.filter((r) => {
      const matchesQuery =
        !q ||
        String(r.dataset_name ?? "").toLowerCase().includes(q) ||
        String(r.best_model ?? "").toLowerCase().includes(q) ||
        String(r.status ?? "").toLowerCase().includes(q);
      const matchesGate =
        gateFilter === "all" || (r.gate_decision ?? "none") === gateFilter;
      return matchesQuery && matchesGate;
    });
  }, [runs, query, gateFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredRuns.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const visibleRuns = filteredRuns.slice(
    (safePage - 1) * PAGE_SIZE,
    safePage * PAGE_SIZE
  );

  const promotedCount = runs.filter((r) => r.gate_decision === "promote").length;
  const deployedCount = runs.filter((r) => Boolean(r.model_version)).length;

  return (
    <div>
      <div className="workspace-hero">
        <div>
          <span className="eyebrow">WORKSPACE / PIPELINE ACTIF</span>
          <h2>Machine Learning Workspace</h2>
          <p className="muted">
            Pilotez vos agents IA et automatisez votre cycle de vie Machine Learning tabulaire.
          </p>
        </div>
        <span className="badge-active">SYSTÈME ACTIF</span>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-icon">📊</span>
            <span className="kpi-tag ok">Prêt</span>
          </div>
          <div className="kpi-value">{runs.length}</div>
          <div className="kpi-label">Exécutions enregistrées</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-icon">🤖</span>
            <span className="kpi-tag info">LangGraph</span>
          </div>
          <div className="kpi-value">4</div>
          <div className="kpi-label">Agents spécialisés (Data, Train, QA, Release)</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-icon">🛡️</span>
            <span className="kpi-tag ok">Gate</span>
          </div>
          <div className="kpi-value">{promotedCount}</div>
          <div className="kpi-label">Modèles promus par le Quality Gate</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span className="kpi-icon">🚀</span>
            <span className="kpi-tag info">K8s</span>
          </div>
          <div className="kpi-value">{deployedCount}</div>
          <div className="kpi-label">Versions associées au déploiement</div>
        </div>
      </div>

      <div className="runs-panel">
        <div className="section-header">
          <div className="runs-title-group">
            <h3>Exécutions récentes</h3>
            {runs.length > 0 && (
              <span className="count-pill">
                {filteredRuns.length} / {runs.length}
              </span>
            )}
          </div>

          <div className="runs-controls">
            {!collapsed && runs.length > 0 && (
              <>
                <input
                  type="search"
                  className="compact-input"
                  placeholder="Filtrer dataset, modèle…"
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setPage(1);
                  }}
                />
                <select
                  className="compact-select"
                  aria-label="Filtrer par décision du gate"
                  value={gateFilter}
                  onChange={(e) => {
                    setGateFilter(e.target.value);
                    setPage(1);
                  }}
                >
                  <option value="all">Tous les gates</option>
                  <option value="promote">promote</option>
                  <option value="reject">reject</option>
                </select>
              </>
            )}
            <button
              type="button"
              className="collapse-btn"
              onClick={() => setCollapsed((c) => !c)}
            >
              {collapsed ? "Afficher" : "Réduire"}
            </button>
          </div>
        </div>

        {!collapsed && (
          <>
            {loading && <p className="muted">Chargement…</p>}
            {error && (
              <p className="error">
                Impossible de joindre l’API ({error}). Le serveur uvicorn tourne-t-il
                sur le port 8080 ?
              </p>
            )}
            {!loading && !error && filteredRuns.length === 0 && (
              <p className="muted">Aucune exécution correspondante.</p>
            )}

            {visibleRuns.length > 0 && (
              <>
                <div className="table-wrap desktop-only compact-table">
                  <table className="clickable">
                    <thead>
                      <tr>
                        <th>Dataset</th>
                        <th>Tâche</th>
                        <th>Statut</th>
                        <th>Meilleur modèle</th>
                        <th>Gate</th>
                        <th>Version</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visibleRuns.map((r) => (
                        <tr key={r.run_id} onClick={() => onOpen(r.run_id)}>
                          <td>
                            <strong>{r.dataset_name}</strong>{" "}
                            <small className="muted">v{r.dataset_version}</small>
                          </td>
                          <td>{r.task_type ?? "—"}</td>
                          <td>
                            <StatusBadge status={r.status} />
                          </td>
                          <td className="mono">{r.best_model ?? "—"}</td>
                          <td>
                            <span className={`pill pill-gate-${r.gate_decision ?? "none"}`}>
                              {r.gate_decision ?? "—"}
                            </span>
                          </td>
                          <td>{r.model_version ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="run-cards mobile-only">
                  {visibleRuns.map((r) => (
                    <article
                      key={r.run_id}
                      className="run-card clickable"
                      onClick={() => onOpen(r.run_id)}
                    >
                      <div className="run-card-top">
                        <div>
                          <strong>{r.dataset_name}</strong>{" "}
                          <small className="muted">v{r.dataset_version}</small>
                        </div>
                        <StatusBadge status={r.status} />
                      </div>
                      <div className="run-card-meta">
                        <span>
                          <strong>Tâche :</strong> {r.task_type ?? "—"}
                        </span>
                        <span>
                          <strong>Gate :</strong>{" "}
                          <span className={`pill pill-gate-${r.gate_decision ?? "none"}`}>
                            {r.gate_decision ?? "—"}
                          </span>
                        </span>
                        <span>
                          <strong>Modèle :</strong> <span className="mono">{r.best_model ?? "—"}</span>
                        </span>
                        <span>
                          <strong>Version :</strong> {r.model_version ?? "—"}
                        </span>
                      </div>
                    </article>
                  ))}
                </div>

                {totalPages > 1 && (
                  <div className="pagination-bar">
                    <span className="muted">
                      Page {safePage} sur {totalPages}
                    </span>
                    <div className="pagination-buttons">
                      <button
                        type="button"
                        disabled={safePage <= 1}
                        onClick={() => setPage((p) => Math.max(1, p - 1))}
                      >
                        ← Précédent
                      </button>
                      <button
                        type="button"
                        disabled={safePage >= totalPages}
                        onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                      >
                        Suivant →
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )}
      </div>
    </div>
  );
}

export default function App() {
  // view : "list" | "new" | "run" | "test"
  const [view, setView] = useState("list");
  const [selected, setSelected] = useState(null);
  const [theme, setTheme] = useState(getInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("mlops-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  function openRun(id) {
    setSelected(id);
    setView("run");
  }

  function toggleTheme() {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }

  return (
    <>
      <NetworkBackground />
      <main className="page">
        <header className="topbar">
          <div className="brand-block">
            <div className="brand-logo" aria-hidden="true">⚡</div>
            <div>
              <h1>NEXUS MLOPS</h1>
              <p className="subtitle">AGENTIC PIPELINE · SILO · MLFLOW · KUBERNETES</p>
            </div>
          </div>

          <div className="topbar-actions">
            <span className="status-pill-live">● Système opérationnel</span>
            <button
              type="button"
              className="theme-toggle"
              onClick={toggleTheme}
              aria-label="Basculer entre thème clair et thème sombre"
            >
              {theme === "dark" ? "☀ Clair" : "🌙 Sombre"}
            </button>
          </div>
        </header>

        <nav className="nav" aria-label="Navigation principale">
          <button
            type="button"
            className={view === "list" || view === "run" ? "active" : ""}
            onClick={() => setView("list")}
          >
            Vue d’ensemble & Runs
          </button>
          <button
            type="button"
            className={view === "new" ? "active" : ""}
            onClick={() => setView("new")}
          >
            + Nouveau dataset
          </button>
          <button
            type="button"
            className={view === "test" ? "active" : ""}
            onClick={() => setView("test")}
          >
            Déploiement & Test
          </button>
        </nav>

        {view === "list" && <RunList onOpen={openRun} />}
        {view === "new" && <NewDataset onStarted={openRun} />}
        {view === "test" && <ModelTest />}
        {view === "run" && (
          <RunDetail runId={selected} onBack={() => setView("list")} />
        )}

        <footer className="app-footer">
          <span>NEXUS MLOPS · Multi-Agent Tabular Pipeline</span>
          <span>Silo · MLflow · Kubernetes</span>
        </footer>
      </main>
    </>
  );
}
