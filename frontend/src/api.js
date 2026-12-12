// Adresse de l'API de contrôle (FastAPI). Le CORS autorise http://localhost:5173.
export const API = "http://localhost:8080";

async function readError(res, path) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (body.detail) return JSON.stringify(body.detail);
  } catch {
    // pas de JSON : on garde le message générique
  }
  return `Erreur ${res.status} sur ${path}`;
}

export async function getJSON(path) {
  const res = await fetch(`${API}${path}`);
  if (!res.ok) throw new Error(await readError(res, path));
  return res.json();
}

export async function postJSON(path, body) {
  const res = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await readError(res, path));
  return res.json();
}

// Envoi d'un formulaire avec fichier (multipart). Ne pas fixer Content-Type :
// le navigateur ajoute lui-même la bonne valeur avec le séparateur.
export async function postForm(path, formData) {
  const res = await fetch(`${API}${path}`, { method: "POST", body: formData });
  if (!res.ok) throw new Error(await readError(res, path));
  return res.json();
}