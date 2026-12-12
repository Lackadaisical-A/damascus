// The controller sends OpenCV JPEGs in a multipart stream. HTTP chunks may
// split a JPEG marker or include several frames. Display only the latest one.
export class CameraFrames {
  private pending = new Uint8Array()
  push(chunk: Uint8Array) {
    const bytes = new Uint8Array(this.pending.length + chunk.length)
    bytes.set(this.pending)
    bytes.set(chunk, this.pending.length)
    let start =
      this.pending.length >= 2 && bytes[0] === 255 && bytes[1] === 216 ? 0 : -1
    let newest: Uint8Array<ArrayBuffer> | undefined
    for (
      let i = Math.max(0, this.pending.length - 1);
      (i = bytes.indexOf(255, i)) >= 0 && i + 1 < bytes.length;
      i++
    ) {
      if (start < 0 && bytes[i + 1] === 216) start = i
      else if (start >= 0 && bytes[i + 1] === 217) {
        newest = bytes.subarray(start, i + 2)
        start = -1
      }
    }
    this.pending =
      start >= 0
        ? bytes.subarray(start)
        : bytes.subarray(bytes.length - (bytes.at(-1) === 255 ? 1 : 0))
    if (this.pending.length > 4 * 1024 * 1024)
      throw Error('Invalid camera frame')
    return newest
  }
}
