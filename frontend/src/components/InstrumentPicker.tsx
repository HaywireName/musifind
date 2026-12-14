import type { Instrument, Upload } from "../api";
import { INSTRUMENTS } from "../api";
import { INSTRUMENT_ICON } from "../icons";

const LABEL: Record<Instrument, string> = { guitar: "Guitar", piano: "Piano", drums: "Drums" };

function presenceText(p: number | null | undefined): { text: string; tone: string } | null {
  if (p === null || p === undefined) return null;
  if (p >= 0.66) return { text: "Likely present", tone: "text-emerald-700" };
  if (p >= 0.33) return { text: "Possibly present", tone: "text-amber-700" };
  return { text: "Not clearly detected", tone: "text-slate-500" };
}

interface Props {
  upload: Upload;
  selected: Instrument | null;
  disabled: boolean;
  onSelect: (i: Instrument) => void;
}

export default function InstrumentPicker({ upload, selected, disabled, onSelect }: Props) {
  const analyzing = upload.status === "uploaded" || upload.status === "analyzing";
  return (
    <section aria-labelledby="pick-heading" className="w-full">
      <h2 id="pick-heading" className="mb-4 text-center text-base font-medium text-slate-700">
        Which instrument should MusiFind write out?
      </h2>
      <div role="group" aria-label="Instrument" className="grid grid-cols-1 gap-3 sm:grid-cols-3 sm:gap-4">
        {INSTRUMENTS.map((inst) => {
          const Icon = INSTRUMENT_ICON[inst];
          const pres = presenceText(upload.presence?.[inst]?.probability);
          const active = selected === inst;
          return (
            <button
              key={inst}
              type="button"
              aria-pressed={active}
              disabled={disabled}
              onClick={() => onSelect(inst)}
              className={[
                "group flex items-center gap-4 rounded-2xl border px-5 py-4 text-left transition sm:flex-col sm:gap-2 sm:py-6 sm:text-center",
                "backdrop-blur-md disabled:cursor-not-allowed",
                active
                  ? "border-brand-600 bg-brand-600 text-white shadow-[0_12px_32px_-10px_rgba(109,40,217,0.6)]"
                  : "border-brand-100 bg-white/80 text-brand-900 shadow-[0_6px_24px_-14px_rgba(91,33,182,0.35)] hover:-translate-y-0.5 hover:border-brand-500 hover:bg-white disabled:opacity-60 disabled:hover:translate-y-0",
              ].join(" ")}
            >
              <span
                className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl transition ${
                  active ? "bg-white/15 text-white" : "bg-brand-50 text-brand-700 group-hover:bg-brand-100"
                }`}
              >
                <Icon className="h-9 w-9" />
              </span>
              <span className="flex flex-col sm:items-center">
                <span className="text-lg font-semibold tracking-tight">{LABEL[inst]}</span>
                <span className={`text-xs ${active ? "text-brand-100" : pres?.tone ?? "text-slate-500"}`}>
                  {analyzing ? "Detecting…" : pres ? `${pres.text} (${Math.round((upload.presence?.[inst]?.probability ?? 0) * 100)}%)` : " "}
                </span>
              </span>
            </button>
          );
        })}
      </div>
      <p className="mt-3 text-center text-xs text-slate-500" aria-live="polite">
        {analyzing
          ? "Estimating which instruments are present. You can choose one now."
          : upload.presence
            ? upload.presence_refined
              ? "Presence updated from the full separation. Figures are estimates; any instrument can be selected."
              : "Presence figures are quick estimates. Any instrument can be selected."
            : upload.presence_error
              ? `Instrument detection was unavailable (${upload.presence_error}). Any instrument can still be selected.`
              : ""}
      </p>
    </section>
  );
}
