import { useRef, useState } from "react";
import { UploadIcon } from "../icons";

const ACCEPT = [".mp3", ".wav", ".flac"];

interface Props {
  maxMb: number;
  busy: boolean;
  progress: number | null; // upload bytes fraction while sending
  error: string | null;
  fileName: string | null;
  onFile: (f: File) => void;
  compact?: boolean;
}

export function validateFile(f: File, maxMb: number): string | null {
  const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
  if (!ACCEPT.includes(ext)) return "Please choose an MP3 file.";
  if (f.size === 0) return "That file is empty.";
  if (f.size > maxMb * 1024 * 1024) return `That file is larger than ${maxMb} MB.`;
  return null;
}

export default function Uploader({ maxMb, busy, progress, error, fileName, onFile, compact }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);

  const pick = (files: FileList | null) => {
    if (busy || !files || files.length === 0) return;
    onFile(files[0]);
  };

  return (
    <div className="w-full">
      <div
        role="button"
        tabIndex={busy ? -1 : 0}
        aria-disabled={busy}
        aria-describedby="upload-help"
        onClick={() => !busy && input.current?.click()}
        onKeyDown={(e) => {
          if (!busy && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            input.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          pick(e.dataTransfer.files);
        }}
        className={[
          "group relative flex w-full cursor-pointer flex-col items-center justify-center gap-3 rounded-3xl border-2 border-dashed px-6 text-center transition",
          "bg-white/70 backdrop-blur-md shadow-[0_8px_40px_-12px_rgba(91,33,182,0.25)]",
          compact ? "py-5" : "py-10 sm:py-12",
          drag ? "border-brand-600 bg-brand-50/90 scale-[1.01]" : "border-brand-200 hover:border-brand-500 hover:bg-white/85",
          busy ? "cursor-progress opacity-90" : "",
        ].join(" ")}
      >
        <span className={`flex items-center justify-center rounded-2xl bg-brand-100 text-brand-700 ${compact ? "h-10 w-10" : "h-14 w-14"}`}>
          <UploadIcon className={compact ? "h-5 w-5" : "h-7 w-7"} />
        </span>
        {fileName ? (
          <p className="max-w-full truncate text-base font-semibold text-brand-900" title={fileName}>
            {fileName}
          </p>
        ) : (
          <p className="text-lg font-semibold text-brand-900">
            Drop an MP3 here, or <span className="text-brand-700 underline decoration-brand-300 underline-offset-4">browse</span>
          </p>
        )}
        <p id="upload-help" className="text-sm text-slate-600">
          {fileName ? "Click or drop a new file to start over." : `Instrumental recordings up to ${maxMb} MB. Files are deleted automatically.`}
        </p>
        {progress !== null && (
          <div className="mt-1 w-full max-w-xs">
            <div
              className="h-1.5 overflow-hidden rounded-full bg-brand-100"
              role="progressbar"
              aria-label="Upload progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(progress * 100)}
            >
              <div className="h-full rounded-full bg-brand-600 transition-[width]" style={{ width: `${Math.round(progress * 100)}%` }} />
            </div>
            <p className="mt-1.5 text-xs text-slate-600">{progress < 1 ? `Uploading… ${Math.round(progress * 100)}%` : "Checking and decoding the audio…"}</p>
          </div>
        )}
      </div>
      <input
        ref={input}
        type="file"
        accept={[...ACCEPT, "audio/mpeg"].join(",")}
        className="sr-only"
        tabIndex={-1}
        aria-hidden="true"
        onChange={(e) => {
          pick(e.target.files);
          e.target.value = "";
        }}
      />
      {error && (
        <p role="alert" className="mt-3 rounded-xl border border-red-200 bg-red-50/90 px-4 py-2.5 text-sm text-red-800">
          {error}
        </p>
      )}
    </div>
  );
}
