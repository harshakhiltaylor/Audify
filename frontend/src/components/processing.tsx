import { useEffect, useState } from "react"
import { Button } from "@/components/ui/button"

export function Processing({ name, onCancel }: { name: string; onCancel: () => void }) {
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    const timer = window.setTimeout(() => setSlow(true), 5000)
    return () => window.clearTimeout(timer)
  }, [])

  return (
    <div className="rounded-3xl bg-card p-7">
      <div role="status">
        <p className="font-wide text-2xl">Removing the noise</p>
        <p className="mt-3 truncate text-[15px] text-muted-foreground">{name}</p>
        <div className="mt-8 h-1.5 overflow-hidden rounded-full bg-muted">
          <div className="h-full w-1/3 animate-[slide_1.4s_ease-in-out_infinite_alternate] rounded-full bg-primary" />
        </div>
        <p className="mt-4 min-h-12 text-[15px] text-muted-foreground">
          {slow && "Still working. This takes about 10 seconds after a quiet period, and more for long recordings."}
        </p>
      </div>
      <Button variant="secondary" className="mt-4" onClick={onCancel}>
        Cancel
      </Button>
    </div>
  )
}
