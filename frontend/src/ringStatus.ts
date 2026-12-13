// Changes to this text never authorize movement.
export function cameraNotice(issue: string, persistent: string) {
  if (issue === 'Show one ring on a light background.' ||
      issue === 'Show one peg on a light background.' ||
      issue === 'Waiting for fresh camera measurements.') {
    return persistent === issue ? issue : ''
  }
  return issue
}

export function reviewStatus(s: {
  running: boolean, message: string, online: boolean, changeHeight: boolean,
  busy: boolean, camera: string, expired: boolean, stale: boolean,
  reviewed: boolean, model: boolean,
}) {
  const warning = (text: string) => ({ warn: true, text })
  const info = (text: string) => ({ warn: false, text })
  if (!s.online) return warning('Console disconnected.')
  if (s.running) return info(s.message)
  if (s.changeHeight) return warning('Apply the support height before checking.')
  if (s.busy) return info('Querying Instant Policy…')
  if (s.expired) return warning('Preview expired. Refresh the path to run.')
  if (s.stale) return warning('Setup changed. Check the path again.')
  if (s.camera) return warning(s.camera)
  if (s.model) return info('Model preview only. Use a checked path to run.')
  if (s.reviewed) return info('Review the sweep. Studio verifies live targets again at start.')
  return info('Start with the empty arm high and clear. Keep both parts in view.')
}
