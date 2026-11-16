export interface PhraseAccumulatorOptions {
  /** Minimum time (ms) between registering identical signs (defaults to 1000ms). */
  duplicateDebounceMs?: number
  /** Inactivity pause (ms) before finalizing an accumulated phrase (defaults to 1500ms). */
  pauseThresholdMs?: number
  /** Callback whenever a new distinct sign is added to the current phrase. */
  onSignAdded?: (sign: string, phrase: string[]) => void
  /** Callback whenever an accumulated phrase completes after a pause. */
  onPhraseComplete?: (phrase: string) => void
}

export class PhraseAccumulator {
  private currentPhrase: string[] = []
  private lastSign: string | null = null
  private lastSignTimestamp = 0
  private pauseTimer: ReturnType<typeof setTimeout> | null = null
  private duplicateDebounceMs: number
  private pauseThresholdMs: number
  private onSignAdded?: (sign: string, phrase: string[]) => void
  private onPhraseComplete?: (phrase: string) => void

  constructor(options: PhraseAccumulatorOptions = {}) {
    this.duplicateDebounceMs = options.duplicateDebounceMs ?? 1000
    this.pauseThresholdMs = options.pauseThresholdMs ?? 1500
    this.onSignAdded = options.onSignAdded
    this.onPhraseComplete = options.onPhraseComplete
  }

  public addSign(sign: string, confidence: number): void {
    if (!sign || sign === 'unknown' || sign === 'error' || confidence < 0.7) {
      return
    }

    const now = Date.now()
    // Suppress rapid identical predictions from overlapping sliding windows
    if (sign === this.lastSign && now - this.lastSignTimestamp < this.duplicateDebounceMs) {
      this.lastSignTimestamp = now
      // Reset pause timer since user is still actively signing
      this.resetPauseTimer()
      return
    }

    this.lastSign = sign
    this.lastSignTimestamp = now
    this.currentPhrase.push(sign)

    this.onSignAdded?.(sign, [...this.currentPhrase])
    this.resetPauseTimer()
  }

  private resetPauseTimer(): void {
    if (this.pauseTimer !== null) {
      clearTimeout(this.pauseTimer)
    }

    this.pauseTimer = setTimeout(() => {
      this.finalizePhrase()
    }, this.pauseThresholdMs)
  }

  public finalizePhrase(): void {
    if (this.pauseTimer !== null) {
      clearTimeout(this.pauseTimer)
      this.pauseTimer = null
    }

    if (this.currentPhrase.length === 0) return

    const fullPhrase = this.currentPhrase.join(' ')
    this.currentPhrase = []
    this.lastSign = null
    this.onPhraseComplete?.(fullPhrase)
  }

  public reset(): void {
    if (this.pauseTimer !== null) {
      clearTimeout(this.pauseTimer)
      this.pauseTimer = null
    }
    this.currentPhrase = []
    this.lastSign = null
    this.lastSignTimestamp = 0
  }

  public getCurrentPhrase(): string[] {
    return [...this.currentPhrase]
  }
}
