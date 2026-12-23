import type { Version } from "./api"

export const MODEL_NAMES: Record<Version["id"], string> = {
  noisy: "Original",
  lstm: "BiLSTM",
  dnn: "DNN",
}
