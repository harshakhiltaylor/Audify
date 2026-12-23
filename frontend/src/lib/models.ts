import type { Version } from "./api"

export const MODEL_NAMES: Record<Version["id"], string> = {
  noisy: "Original",
  v2: "BiLSTM v2",
  lstm: "BiLSTM",
  dnn: "DNN",
}
