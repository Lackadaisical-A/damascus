import { findPad, type PadView } from './pad'
import weightsUrl from './pad.f32?url'

// One worker per still. Keep model inference off the camera and UI threads.
self.onmessage = async ({
  data,
}: MessageEvent<{ image: ImageData; view: PadView }>) => {
  try {
    const response = await fetch(weightsUrl)
    if (!response.ok) throw Error('Could not load pad weights')
    const weights = new Float32Array(await response.arrayBuffer())
    self.postMessage(findPad(data.image, data.view, weights))
  } catch {
    self.postMessage('error')
  }
}
