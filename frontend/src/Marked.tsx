import type { ReactNode } from 'react'
import type { Flag } from './types'

/** Generated text with its weak sentences underlined and scored, like marked work. */
export function Marked({ text, flags }: { text: string; flags: Flag[] }) {
  const spots = flags
    .map((flag) => ({ flag, at: text.indexOf(flag.claim) }))
    .filter((s) => s.at >= 0)
    .sort((a, b) => a.at - b.at)

  const parts: ReactNode[] = []
  let from = 0
  for (const { flag, at } of spots) {
    if (at < from) continue
    parts.push(text.slice(from, at))
    from = at + flag.claim.length
    // Keep the score on the same line as the sentence's last word.
    const lastWord = flag.claim.lastIndexOf(' ') + 1
    parts.push(
      <mark key={at}>
        {flag.claim.slice(0, lastWord)}
        <span className="nowrap">
          {flag.claim.slice(lastWord)}
          <span className="score">
            <span className="visually-hidden"> Weak, scored </span>
            {flag.similarity.toFixed(2)}
          </span>
        </span>
      </mark>,
    )
  }
  parts.push(text.slice(from))
  return <>{parts}</>
}

/** One stroke per checked claim, weak ones in red, with the 25% failing line. */
export function ClaimTally({ below, checked }: { below: number; checked: number }) {
  const gap = 4
  const limit = checked * 0.25 * gap - gap / 2
  return (
    <svg
      className="tally"
      viewBox={`0 0 ${checked * gap} 34`}
      preserveAspectRatio="none"
      role="img"
      aria-label={`${below} of ${checked} claims are below the threshold. The limit is ${Math.floor(checked * 0.25)}.`}
    >
      {Array.from({ length: checked }, (_, i) => (
        <line
          key={i}
          x1={i * gap + 1}
          x2={i * gap + 1}
          y1={8}
          y2={26}
          className={i < below ? 'weak' : undefined}
        />
      ))}
      <line x1={limit} x2={limit} y1={0} y2={34} className="limit" />
    </svg>
  )
}
