// Presentation only. Routes and stored chat metadata always use the original IDs.
export function sourceName(project: string | undefined, id: string) {
  return project ? project + " / " + id : id;
}

export function availableName(base: string, taken: Set<string>) {
  if (!taken.has(base)) return base;
  for (let n = 2; ; n++) {
    const suffix = "-" + n;
    const candidate = base.slice(0, 64 - suffix.length) + suffix;
    if (!taken.has(candidate)) return candidate;
  }
}

export function displayTitle(title: string | undefined, fallback: string) {
  return title?.trim() || fallback;
}
