// Text that appears letter by letter. CSS only, so layout never jumps.
export function Typed({
  text,
  delay = 0,
  speed = 14,
}: {
  text: string;
  delay?: number;
  speed?: number;
}) {
  let n = 0;
  return (
    <span key={text}>
      <span className="sr-only select-none">{text}</span>
      <span aria-hidden>
        {text.split(/(\s+)/).map((word, w) =>
          /^\s+$/.test(word) ? (
            word.includes("\n") ? (
              word.replace(/[^\n]/g, "")
            ) : (
              " "
            )
          ) : (
            <span key={w} className="word">
              {Array.from(word).map((c, i) => (
                <span
                  key={i}
                  className="ch"
                  style={{ animationDelay: delay + n++ * speed + "ms" }}
                >
                  {c}
                </span>
              ))}
            </span>
          ),
        )}
      </span>
    </span>
  );
}
