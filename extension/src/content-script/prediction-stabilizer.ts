export interface PredictionStabilizerOptions {
  /** Number of recent accepted predictions to consider (default: 3). */
  windowSize?: number
  /** Minimum matching votes inside the window before confirming a sign (default: 2). */
  minVotes?: number
}

/**
 * Multi-frame majority-vote stabilizer preventing single-frame flickers from
 * reaching PhraseAccumulator, Gemini, or Text-to-Speech.
 */
export class PredictionStabilizer {
  private windowSize: number
  private minVotes: number
  private history: string[] = []

  constructor(options: PredictionStabilizerOptions = {}) {
    this.windowSize = Math.max(1, options.windowSize ?? 3)
    this.minVotes = Math.max(1, Math.min(options.minVotes ?? 2, this.windowSize))
  }

  /**
   * Push an accepted prediction label. Returns the stabilized sign label once
   * it has at least `minVotes` occurrences inside the recent window, else `null`.
   */
  public push(label: string, bypass = false): string | null {
    if (!label) return null
    if (bypass) {
      this.reset()
      return label
    }
    this.history.push(label)
    if (this.history.length > this.windowSize) {
      this.history.shift()
    }
    let count = 0
    for (const item of this.history) {
      if (item === label) count++
    }
    return count >= this.minVotes ? label : null
  }

  public reset(): void {
    this.history = []
  }
}
