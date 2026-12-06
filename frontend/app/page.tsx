import Link from "next/link";

function LeafMark() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10 sm:h-12 sm:w-12" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M9 39C8 21 20 8 40 7c1 20-9 33-31 32Z" />
      <path d="M9 39 31 17" />
      <path d="M17 31v-8M23 26v-8M26 33h8M21 38h9" />
    </svg>
  );
}

export default function LandingPage() {
  return (
    <main
      className="relative flex min-h-[100svh] w-full items-center justify-center bg-[#16351f] bg-cover bg-center bg-no-repeat px-6 py-10"
      style={{ backgroundImage: "url('/phytoryx-forest.webp')" }}
    >
      {/* Subtle dark-green shade behind the text only; the photograph itself is untouched and unblurred. */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{ background: "radial-gradient(ellipse 60% 55% at 50% 52%, rgba(9,40,22,0.58) 0%, rgba(9,40,22,0.38) 50%, rgba(9,40,22,0) 100%)" }}
      />

      <div className="relative z-10 flex w-full max-w-3xl flex-col items-center text-center text-[#f8f4e6]">
        <div className="flex w-full items-center justify-center gap-4 text-[#d4e8b8]">
          <span aria-hidden="true" className="hidden h-px w-24 bg-current opacity-50 sm:block md:w-40" />
          <LeafMark />
          <span aria-hidden="true" className="hidden h-px w-24 bg-current opacity-50 sm:block md:w-40" />
        </div>

        <h1 className="font-display mt-5 text-[clamp(2.5rem,10vw,6.25rem)] font-normal leading-none tracking-[0.1em] [text-shadow:0_2px_24px_rgba(5,25,12,0.45)]">
          PHYTORYX
        </h1>

        <p className="font-display mt-6 text-[clamp(1.25rem,3.6vw,2.25rem)] font-normal italic leading-snug [text-shadow:0_1px_16px_rgba(5,25,12,0.5)]">
          Intelligence Rooted in Nature.
        </p>

        <p className="font-display mt-5 max-w-xl text-[clamp(0.95rem,2vw,1.25rem)] font-normal leading-relaxed text-[#f8f4e6]/95 [text-shadow:0_1px_12px_rgba(5,25,12,0.55)]">
          Exploring botanical patterns and environmental insights through artificial intelligence.
        </p>

        <Link
          href="/v2"
          className="mt-9 inline-flex items-center gap-2 rounded-full bg-[#d4e8b8] px-7 py-3 text-sm font-semibold text-[#143222] shadow-[0_6px_20px_rgba(5,25,12,0.28)] transition duration-300 hover:-translate-y-0.5 hover:bg-[#e2f1c9] hover:shadow-[0_10px_26px_rgba(5,25,12,0.34)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#f8f4e6] sm:text-base"
        >
          Start Analysis <span aria-hidden="true">→</span>
        </Link>
      </div>
    </main>
  );
}
