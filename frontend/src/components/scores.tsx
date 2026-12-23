import type { Metrics, ModelId } from "@/lib/api"
import { MODEL_NAMES } from "@/lib/models"
import { cn } from "@/lib/utils"

const ROWS = [
  { key: "pesq", name: "Sound quality", detail: "PESQ, 1 to 4.6", digits: 2, unit: "" },
  { key: "stoi", name: "Intelligibility", detail: "STOI, 0 to 1", digits: 2, unit: "" },
  { key: "segsnr", name: "Voice over noise", detail: "Segmental SNR in dB", digits: 1, unit: "" },
] as const

/** The API reports 0 for both when a score can't be computed. */
const missing = (m: Metrics, key: (typeof ROWS)[number]["key"]) =>
  key !== "segsnr" && m[`${key}_noisy`] === 0 && m[`${key}_enhanced`] === 0

export function Scores({ models }: { models: { id: ModelId; metrics: Metrics }[] }) {
  return (
    <div className="overflow-x-auto [--score:1.05rem] sm:[--score:1.25rem]">
      <table className="w-full text-left tabular-nums">
        <caption className="sr-only">Scores against the clean original. Higher is better.</caption>
        <thead>
          <tr className="text-[15px] text-muted-foreground [&>th]:pr-3 [&>th]:pb-3 [&>th]:font-medium">
            <th scope="col">
              <span className="sr-only">Score. </span>Higher is better
            </th>
            <th scope="col">Original</th>
            {models.map((m) => (
              <th key={m.id} scope="col">
                {MODEL_NAMES[m.id]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((row) => {
            const show = (m: Metrics, v: number) =>
              missing(m, row.key) ? "n/a" : `${v.toFixed(row.digits)}${row.unit}`.replace("-", "\u2212")
            const before = models[0].metrics[`${row.key}_noisy`]
            return (
              <tr key={row.key} className="border-t [&>*]:py-3.5 [&>*]:pr-3 sm:[&>*]:pr-4">
                <th scope="row" className="font-medium">
                  {row.name}
                  <span className="block text-sm font-normal text-muted-foreground">{row.detail}</span>
                </th>
                <td className="text-(length:--score) whitespace-nowrap text-muted-foreground">{show(models[0].metrics, before)}</td>
                {models.map((m) => {
                  const after = m.metrics[`${row.key}_enhanced`]
                  const text = show(m.metrics, after)
                  const better = Number(after.toFixed(row.digits)) > Number(before.toFixed(row.digits))
                  return (
                    <td key={m.id} className={cn("text-(length:--score) font-semibold whitespace-nowrap", better && "text-primary")}>
                      {text}
                      {better && <span className="sr-only"> (improved)</span>}
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
