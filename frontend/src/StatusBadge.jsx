const STATUS_LABELS = {
  RUNNING: "En cours",
  WAITING_APPROVAL: "Attente d’approbation",
  SUCCEEDED: "Réussi",
  REJECTED: "Rejeté",
  FAILED: "Échec",
};

export function StatusBadge({ status }) {
  if (!status) return null;
  return (
    <span className={`badge badge-${status}`}>
      {STATUS_LABELS[status] ?? status}
    </span>
  );
}