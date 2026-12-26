export function pollInterval(status) {
  return ['queued', 'processing', 'cancelling', 'running', 'starting'].includes(status) ? 400 : 5000;
}

export function retainEqual(previous, incoming) {
  return JSON.stringify(previous) === JSON.stringify(incoming) ? previous : incoming;
}

export function shouldRefreshEvents(previous, current) {
  return Boolean(current && (!previous || previous.id !== current.id || previous.status !== current.status
    || previous.processed_frames !== current.processed_frames));
}
