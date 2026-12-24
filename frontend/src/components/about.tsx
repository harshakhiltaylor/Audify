const STEPS = [
  {
    title: "Slice",
    body: "Your recording becomes 16 kHz mono, is brought to an even volume, and is cut into overlapping 32 millisecond frames.",
  },
  {
    title: "Predict",
    body: "For every frame, the network estimates how the voice alone would look. The DNN sees three frames at a time and the BiLSTM eleven. BiLSTM v2 listens to many seconds, in both directions.",
  },
  {
    title: "Rebuild",
    body: "The prediction is applied to your recording and turned back into sound. BiLSTM v2 decides how much of each frequency to keep at every moment, instead of drawing the voice from scratch.",
  },
]

const RESULTS = [
  { name: "Original", pesq: "1.95", stoi: "0.92", snr: "1.2 dB" },
  { name: "DNN", pesq: "2.17", stoi: "0.92", snr: "3.2 dB" },
  { name: "BiLSTM", pesq: "2.39", stoi: "0.92", snr: "4.0 dB" },
  { name: "BiLSTM v2", pesq: "2.79", stoi: "0.94", snr: "8.8 dB", best: true },
]

export function About() {
  return (
    <div className="mx-auto max-w-6xl px-5 sm:px-8">
      <section aria-labelledby="how" className="grid gap-10 py-20 sm:py-28 lg:grid-cols-[2fr_3fr] lg:gap-16">
        <h2 id="how" className="font-wide text-3xl sm:text-4xl">
          What happens to your recording
        </h2>
        <ol className="space-y-8">
          {STEPS.map((step, i) => (
            <li key={step.title} className="grid grid-cols-[2.5rem_1fr] gap-x-2">
              <span aria-hidden="true" className="font-wide text-xl text-primary">
                {i + 1}
              </span>
              <h3 className="text-xl font-semibold">{step.title}</h3>
              <p className="col-start-2 mt-2 max-w-prose leading-relaxed text-muted-foreground">{step.body}</p>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="results" className="grid gap-10 border-t py-20 sm:py-28 lg:grid-cols-[2fr_3fr] lg:gap-16">
        <div>
          <h2 id="results" className="font-wide text-3xl sm:text-4xl">
            Which model to pick
          </h2>
          <p className="mt-5 max-w-prose leading-relaxed text-muted-foreground">
            Start with BiLSTM v2. Across 200 test clips it gave the best sound quality and the strongest noise
            reduction. It leaves a faint trace of the background so that quiet words are not lost. A soft voice
            under loud taps can still come out faint, so speak close to the microphone.
          </p>
        </div>
        <div>
          <table className="w-full text-left tabular-nums">
            <caption className="caption-bottom pt-4 text-left text-[15px] text-muted-foreground">
              Averages over 200 clips from the VoiceBank-DEMAND test set. PESQ rates sound quality, STOI
              intelligibility, and segmental SNR how far the voice stands above the noise. Higher is better.
            </caption>
            <thead>
              <tr className="text-[15px] text-muted-foreground [&>th]:pb-3 [&>th]:font-medium">
                <th scope="col">Version</th>
                <th scope="col">PESQ</th>
                <th scope="col">STOI</th>
                <th scope="col">SNR</th>
              </tr>
            </thead>
            <tbody>
              {RESULTS.map((r) => (
                <tr key={r.name} className={`border-t text-xl [&>*]:py-4 [&>*]:pr-4 ${r.best ? "font-semibold text-primary" : ""}`}>
                  <th scope="row" className="font-semibold">
                    {r.name}
                  </th>
                  <td>{r.pesq}</td>
                  <td className="font-normal text-foreground">{r.stoi}</td>
                  <td>{r.snr}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
