interface ErrorStateProps {
  message: string;
  onRetry: () => void;
}

export default function ErrorState({ message, onRetry }: ErrorStateProps) {
  return (
    <div
      role="alert"
      aria-live="polite"
      className="w-full rounded-2xl border border-red-200 bg-red-50 p-6 text-center sm:p-8"
    >
      <p className="font-display text-lg font-semibold text-red-800">
        Something went wrong
      </p>

      <p className="mx-auto mt-2 max-w-sm text-sm leading-relaxed text-red-700/80">
        {message || "We couldn't complete your prediction. Please try again."}
      </p>

      <button
        type="button"
        onClick={onRetry}
        className="mt-5 rounded-full border border-red-300 bg-white px-6 py-2.5 text-sm font-semibold text-red-700 transition-all hover:bg-red-100 focus:outline-none focus:ring-2 focus:ring-red-400 focus:ring-offset-2"
      >
        Try Again
      </button>
    </div>
  );
}