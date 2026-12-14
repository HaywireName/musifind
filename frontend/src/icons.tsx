// Inline SVG instrument icons. They are decorative (aria-hidden): every button that uses
// them also carries a visible text label.
type P = { className?: string };

export function GuitarIcon({ className }: P) {
  return (
    <svg viewBox="0 0 48 48" className={className} aria-hidden="true" focusable="false" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      {/* head + neck */}
      <path d="M37.5 5.5l5 5-3 3-1.6-.4-9.2 9.2" />
      <path d="M40.5 8.5l-2 2" />
      {/* body: two lobes with waist */}
      <path d="M28.7 22.3c1.8 2.6 1.4 5.3-.6 7.3-1 1-1.4 2.2-1 3.8.9 3.5-.1 6.4-2.6 8.9-4 4-10.6 3.6-14.6-.4s-4.4-10.6-.4-14.6c2.5-2.5 5.4-3.5 8.9-2.6 1.6.4 2.8 0 3.8-1 2-2 4.7-2.4 7.3-.6" />
      <circle cx="19" cy="30.5" r="3" />
      <path d="M14.5 39.5l-3.5-3.5" />
    </svg>
  );
}

export function PianoIcon({ className }: P) {
  return (
    <svg viewBox="0 0 48 48" className={className} aria-hidden="true" focusable="false" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round">
      <rect x="5" y="9" width="38" height="30" rx="3" />
      <path d="M14.5 39V27M24 39V27M33.5 39V27" />
      <g fill="currentColor" stroke="none">
        <rect x="11.5" y="9" width="5" height="18" rx="1" />
        <rect x="21.5" y="9" width="5" height="18" rx="1" />
        <rect x="31.5" y="9" width="5" height="18" rx="1" />
      </g>
    </svg>
  );
}

export function DrumsIcon({ className }: P) {
  return (
    <svg viewBox="0 0 48 48" className={className} aria-hidden="true" focusable="false" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <ellipse cx="24" cy="22" rx="16" ry="5.5" />
      <path d="M8 22v12c0 3 7.2 5.5 16 5.5S40 37 40 34V22" />
      <path d="M13 26.4l4 12M24 27.5v12M35 26.4l-4 12" />
      <path d="M15 3.5l9 15M37 5l-9 13.5" />
      <circle cx="14.4" cy="3" r="1.6" fill="currentColor" />
      <circle cx="37.6" cy="4.4" r="1.6" fill="currentColor" />
    </svg>
  );
}

export function UploadIcon({ className }: P) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 16V4M7 9l5-5 5 5" />
      <path d="M4 15v3a2 2 0 002 2h12a2 2 0 002-2v-3" />
    </svg>
  );
}

export function CheckIcon({ className }: P) {
  return (
    <svg viewBox="0 0 20 20" className={className} aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4.5 10.5l3.5 3.5 7.5-8" />
    </svg>
  );
}

export const INSTRUMENT_ICON = { guitar: GuitarIcon, piano: PianoIcon, drums: DrumsIcon } as const;
