import { expect, it } from 'vitest'
import { CameraFrames } from './frames'

const header = new TextEncoder().encode(
  '--paul\r\nContent-Type: image/jpeg\r\n\r\n',
)
const jpg = (n: number) =>
  new Uint8Array([255, 216, 255, 224, 0, 2, n, 255, 0, 255, 217])
it('recognizes fresh JPEGs with the headers and both markers split across chunks', () => {
  const stream = new CameraFrames()
  const data = new Uint8Array([
    ...header,
    ...jpg(1),
    13,
    10,
    ...header,
    ...jpg(2),
    13,
    10,
  ])
  const seen = []
  for (const byte of data) {
    const frame = stream.push(new Uint8Array([byte]))
    if (frame) seen.push(frame)
  }
  expect(seen).toEqual([jpg(1), jpg(2)])
})
it('discards queued frames and never shows a partial or previous frame', () => {
  const stream = new CameraFrames()
  expect(
    stream.push(
      new Uint8Array([
        ...header,
        ...jpg(1),
        ...header,
        ...jpg(2),
        ...header,
        255,
      ]),
    ),
  ).toEqual(jpg(2))
  expect(stream.push(jpg(3).subarray(1, 5))).toBeUndefined()
  expect(stream.push(jpg(3).subarray(5))).toEqual(jpg(3))
  expect(stream.push(header)).toBeUndefined()
  expect(new CameraFrames().push(jpg(4).subarray(1))).toBeUndefined()
})
