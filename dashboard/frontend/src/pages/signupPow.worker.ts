import { solveProof } from './signupPow'

const BATCH = 20_000

self.onmessage = (event: MessageEvent<{ challenge: string; difficulty: number }>) => {
  const { challenge, difficulty } = event.data
  for (let start = 0; ; start += BATCH) {
    const nonce = solveProof(challenge, difficulty, start, BATCH)
    if (nonce !== null) {
      self.postMessage({ nonce, tried: start + BATCH })
      return
    }
    self.postMessage({ tried: start + BATCH })
  }
}
