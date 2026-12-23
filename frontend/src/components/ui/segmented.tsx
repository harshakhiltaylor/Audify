import { useId } from "react"
import { cn } from "@/lib/utils"

interface SegmentedProps<T extends string> {
  label: string
  options: { value: T; label: string }[]
  value: T
  onChange: (value: T) => void
  className?: string
}

/** One choice out of a few. Native radios keep arrow keys and screen readers working. */
export function Segmented<T extends string>({ label, options, value, onChange, className }: SegmentedProps<T>) {
  const name = useId()
  return (
    <fieldset className={cn("flex min-w-0 gap-1 rounded-xl bg-muted p-1", className)}>
      <legend className="sr-only">{label}</legend>
      {options.map((o) => (
        <label
          key={o.value}
          className="flex h-10 flex-1 items-center justify-center rounded-lg px-3 text-[15px] font-medium whitespace-nowrap text-muted-foreground transition-colors hover:text-foreground has-checked:bg-foreground has-checked:text-background has-focus-visible:ring-2 has-focus-visible:ring-ring"
        >
          <input
            type="radio"
            name={name}
            value={o.value}
            checked={o.value === value}
            onChange={() => onChange(o.value)}
            className="sr-only"
          />
          {o.label}
        </label>
      ))}
    </fieldset>
  )
}
