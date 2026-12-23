import { useCallback, useEffect, useRef, useState } from "react"
import { About } from "@/components/about"
import { InputPanel, type Submit } from "@/components/input-panel"
import { Processing } from "@/components/processing"
import { ResultView } from "@/components/result-view"
import { ShaderBackground } from "@/components/ui/grain-gradient"
import { enhance, type Result, wakeServer } from "@/lib/api"

const REPO = "https://github.com/harshakhiltaylor/Audify"

type Stage =
  | { step: "input"; error: string | null }
  | { step: "processing"; name: string }
  | { step: "result"; result: Result }

export default function App() {
  const [stage, setStage] = useState<Stage>({ step: "input", error: null })
  // The background's grain stands for the noise: it clears on enhanced versions.
  const [noise, setNoise] = useState(1)
  const requestRef = useRef<AbortController | null>(null)

  useEffect(wakeServer, [])

  const reset = useCallback((error: string | null = null) => {
    requestRef.current?.abort()
    setNoise(1)
    setStage({ step: "input", error })
  }, [])

  const submit: Submit = async (noisy, clean, model) => {
    const request = new AbortController()
    requestRef.current = request
    setStage({ step: "processing", name: noisy.name })
    try {
      const result = await enhance(noisy, clean, model, request.signal)
      setStage({ step: "result", result })
      window.scrollTo({ top: 0 })
    } catch (e) {
      if (!request.signal.aborted) reset(e instanceof Error ? e.message : "Something failed. Try again.")
    }
  }

  return (
    <>
      <div className="relative isolate flex min-h-svh flex-col overflow-hidden bg-linear-to-br from-background via-[#3f3cbb] to-[#db4b8f]">
        <ShaderBackground className="absolute inset-0 -z-20" noise={noise} />
        {/* Keeps the headline readable whatever color drifts behind it. */}
        <div className="absolute inset-0 -z-10 bg-linear-to-b from-background/90 via-background/70 to-background/10 lg:bg-linear-to-r lg:from-background/95 lg:via-background/65 lg:to-transparent" />

        <header className="mx-auto flex w-full max-w-6xl items-center justify-between px-5 py-5 sm:px-8">
          <a href="/" className="font-wide rounded text-xl outline-none focus-visible:ring-2 focus-visible:ring-ring">
            Audify
          </a>
          <a
            href={REPO}
            className="rounded-lg bg-background/80 px-3.5 py-2 text-[15px] font-medium outline-none transition-colors hover:bg-background focus-visible:ring-2 focus-visible:ring-ring"
          >
            Source on GitHub
          </a>
        </header>

        <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col justify-center px-3 pt-6 pb-14 sm:px-8">
          {stage.step === "result" ? (
            <ResultView
              result={stage.result}
              onActiveChange={(id) => setNoise(id === "noisy" ? 1 : 0)}
              onReset={() => reset()}
            />
          ) : (
            <div className="grid items-center gap-10 lg:grid-cols-[1.15fr_1fr] lg:gap-14">
              <div className="px-2 sm:px-0">
                <h1 className="font-wide text-[clamp(2.6rem,6.2vw,4.9rem)]">Take the noise out of speech</h1>
                <p className="mt-6 max-w-md text-lg leading-relaxed text-foreground/90">
                  Give Audify a noisy recording. Three neural networks clean it, and you switch between them while it
                  plays to hear the difference.
                </p>
              </div>
              {stage.step === "processing" ? (
                <Processing name={stage.name} onCancel={() => reset()} />
              ) : (
                <InputPanel error={stage.error} onSubmit={submit} onError={reset} />
              )}
            </div>
          )}
        </main>
      </div>

      <About />

      <footer className="border-t">
        <div className="mx-auto flex max-w-6xl flex-wrap justify-between gap-x-10 gap-y-3 px-5 py-8 text-[15px] text-muted-foreground sm:px-8">
          <p>Built by Harsh Tailor. Audify does not keep your recordings.</p>
          <p>
            Samples from{" "}
            <a href="https://datashare.ed.ac.uk/handle/10283/2791" className="underline underline-offset-4 hover:text-foreground">
              VoiceBank-DEMAND
            </a>
            , CC BY 4.0
          </p>
        </div>
      </footer>
    </>
  )
}
