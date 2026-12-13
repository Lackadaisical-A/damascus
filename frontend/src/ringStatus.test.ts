import { expect, test } from 'vitest'
import { cameraNotice, reviewStatus } from './ringStatus'

const review = {
  running: false, message: '', online: true, changeHeight: false,
  busy: false, camera: '', expired: false, stale: false, reviewed: true,
  model: false,
}

test('one missing peg image does not change review text', () => {
  const issue = 'Show one peg on a light background.'
  expect(reviewStatus({ ...review, camera: cameraNotice(issue, '') })).toEqual(reviewStatus(review))
  expect(cameraNotice(issue, issue)).toBe(issue)
  expect(cameraNotice('Several possible pegs.', '')).toBe('Several possible pegs.')
})

test('expiry, controller activity and disconnection override preview status', () => {
  expect(reviewStatus({ ...review, expired: true }).text).toContain('expired')
  expect(reviewStatus({ ...review, model: true }).text).toContain('preview only')
  expect(reviewStatus({ ...review, online: false }).warn).toBe(true)
  expect(reviewStatus({ ...review, running: true, message: 'Lift', expired: true }).text).toBe('Lift')
})
