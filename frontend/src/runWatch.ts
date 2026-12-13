// One watch per checked path. Never resume a run after a lost connection.
export function runWatch(
  send: (action: string, data: object) => void,
  token: string,
  visible: () => boolean,
) {
  let timer: ReturnType<typeof setInterval> | undefined
  let acknowledged = false
  function end() {
    if (timer === undefined) return
    clearInterval(timer)
    timer = undefined
    send('transfer_end', { token })
  }
  return {
    begin() {
      if (timer !== undefined || !visible()) return false
      acknowledged = false
      const deadline = performance.now() + 1500
      send('transfer_begin', { token, clear: true })
      timer = setInterval(() => {
        if (!visible() || (!acknowledged && performance.now() > deadline)) end()
        else send('transfer_watch', { token })
      }, 65)
      return true
    },
    update(active: boolean, valid: boolean) {
      if (!valid || (acknowledged && !active)) end()
      if (active && timer !== undefined) acknowledged = true
    },
    get pending() {
      return timer !== undefined
    },
    end,
  }
}
