import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { runWatch } from './runWatch'

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => { vi.useRealTimers() })

test('one start covers countdown and motion, then completion ends the watch', () => {
  const send = vi.fn()
  const watch = runWatch(send, 'route', () => true)
  expect(watch.begin()).toBe(true)
  expect(watch.begin()).toBe(false)
  watch.update(true, true)
  vi.advanceTimersByTime(4000)
  expect(send).toHaveBeenNthCalledWith(1, 'transfer_begin', { token: 'route', clear: true })
  expect(send.mock.calls.slice(1).every(([action]) => action === 'transfer_watch')).toBe(true)
  expect(send.mock.calls.length).toBeGreaterThan(60)
  watch.update(false, true)
  const count = send.mock.calls.length
  vi.advanceTimersByTime(5000)
  expect(send).toHaveBeenCalledTimes(count)
  expect(watch.pending).toBe(false)
})

test.each(['pause', 'blur', 'disconnect', 'no reply'])('%s cancels without resuming', (reason) => {
  let focused = false
  const send = vi.fn()
  const watch = runWatch(send, 't', () => focused)
  expect(watch.begin()).toBe(false)
  focused = true
  watch.begin()
  if (reason !== 'no reply') watch.update(true, true)
  if (reason === 'pause') watch.end()
  if (reason === 'blur') focused = false
  if (reason === 'disconnect') watch.update(true, false)
  vi.advanceTimersByTime(1600)
  expect(send).toHaveBeenLastCalledWith('transfer_end', { token: 't' })
  const count = send.mock.calls.length
  focused = true
  watch.update(false, true)
  watch.end()
  vi.advanceTimersByTime(1000)
  expect(send).toHaveBeenCalledTimes(count)
})
