/** Open the legacy lab only when explicitly requested; unrelated or CCTV query values stay in the current app. */
export function isSimulationWorkspace(search) {
  const parameters = new URLSearchParams(search);
  if (parameters.has('workspace')) return parameters.get('workspace') === 'simulation';
  return parameters.get('legacy') === '1';
}
