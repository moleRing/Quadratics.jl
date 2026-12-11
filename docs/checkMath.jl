# Check that GitHub typesets the inline math of Markdown files as written
# (CLAUDE.md, Style): print every span it would not, with its file, line and
# reason, and exit with status 1 if there is one. With no files it checks
# docs/ and docs/plans/ of the repository it is run from:
#
#     julia docs/checkMath.jl [file.md …]
#
# GitHub runs Markdown over inline $…$ before it typesets the span: an
# underscore after a brace or bracket can pair with a later one as emphasis
# (which eats both and cancels every span between them), a backslash before
# punctuation (\, \{ \;) is dropped, and < and > are escaped twice. Its code
# form $`…`$ is left alone, so a span holding any of these is written in it
# (< and > as \lt and \gt). GitHub also leaves untypeset a span inside
# single-star emphasis, a span ending in ) right before a ), and a $ after a
# letter, digit, slash or dash or before a letter or digit; test/test_manual.jl
# runs this check on the manual and the developer notes.
module CheckMath

const punctuation = "!\"#\$%&'()*+,-./:;<=>?@[\\]^_`{|}~"

"""
    spans(text) -> Vector of (form, first, last, content, line)

The math spans of a Markdown text outside its code: `form` is `:inline`
(`\$…\$`), `:code` (`\$\`…\`\$`) or `:display` (`\$\$…\$\$`), `first` and
`last` the indices of the opening and the closing delimiter's first
characters.
"""
function spans(text::AbstractString)::Vector{NamedTuple}
    found = NamedTuple[]
    for (from, to) in prose(text)
        i = from
        while i <= to
            c = text[i]
            if c == '\\'
                i = nextind(text, nextind(text, i))
            elseif c == '`'
                i = skipCode(text, i, to)
            elseif c == '$'
                span = mathAt(text, i, to)
                if span === nothing
                    i = nextind(text, i)
                else
                    push!(found, span)
                    i = nextind(text, span.last +
                                      (span.form === :inline ? 0 : 1))
                end
            else
                i = nextind(text, i)
            end
        end
    end
    return found
end

"""
    findings(text) -> Vector of (line, reason, span)

The spans of a Markdown text that GitHub would not typeset as written, each
with the first reason found.
"""
function findings(text::AbstractString)::Vector{NamedTuple}
    found = NamedTuple[]
    for s in spans(text)
        s.form === :display && continue
        reason = delimiterTrouble(text, s)
        if reason === nothing && s.form === :inline
            reason = contentTrouble(text, s)
        end
        reason === nothing && continue
        push!(found, (line = s.line, reason = reason, span = s.content))
    end
    return found
end

# The ranges of a text outside its fenced code blocks.
function prose(text::AbstractString)::Vector{Tuple{Int, Int}}
    ranges = Tuple{Int, Int}[]
    fence = ""
    from = firstindex(text)
    position = firstindex(text)
    for line in eachsplit(text, '\n'; keepempty = true)
        stripped = lstrip(line, ' ')
        indent = length(line) - length(stripped)
        last = position + ncodeunits(line)
        if isempty(fence)
            m = match(r"^(`{3,}|~{3,})", stripped)
            if m !== nothing && indent <= 3
                push!(ranges, (from, prevind(text, position)))
                fence = m.captures[1]
            end
        elseif match(Regex("^\\Q$(fence[1])\\E{$(length(fence)),}\\s*\$"),
                     stripped) !== nothing
            fence = ""
            from = min(last + 1, lastindex(text) + 1)
        end
        position = last + 1
    end
    isempty(fence) && push!(ranges, (from, lastindex(text)))
    return [(a, b) for (a, b) in ranges if a <= b]
end

# The index after the code span that starts at i (or after its backticks if
# nothing closes it).
function skipCode(text::AbstractString, i::Int, to::Int)::Int
    j = i
    while j <= to && text[j] == '`'
        j = nextind(text, j)
    end
    run = j - i
    pattern = Regex("(?<!`)`{$run}(?!`)")
    m = findnext(pattern, text, j)
    return m === nothing || last(m) > to ? j : nextind(text, last(m))
end

# The math span whose opening delimiter is at i, if one closes before `to`
# and, for inline math, before a blank line.
function mathAt(text::AbstractString, i::Int,
                to::Int)::Union{NamedTuple, Nothing}
    line = count(==('\n'), SubString(text, firstindex(text), i)) + 1
    next = nextind(text, i)
    if next <= to && text[next] == '$'
        close = findnext("\$\$", text, nextind(text, next))
        (close === nothing || first(close) > to) && return nothing
        return (form = :display, first = i, last = first(close),
                content = text[nextind(text, next):prevind(text, first(close))],
                line = line)
    elseif next <= to && text[next] == '`'
        close = findnext("`\$", text, nextind(text, next))
        (close === nothing || first(close) > to) && return nothing
        return (form = :code, first = i, last = first(close),
                content = text[nextind(text, next):prevind(text, first(close))],
                line = line)
    end
    j = next
    while j <= to
        c = text[j]
        if c == '\\'
            j = nextind(text, nextind(text, j))
            continue
        end
        c == '$' && return (form = :inline, first = i, last = j,
                            content = text[next:prevind(text, j)],
                            line = line)
        if c == '\n'
            k = nextind(text, j)
            k <= to && text[k] == '\n' && return nothing
        end
        j = nextind(text, j)
    end
    return nothing
end

# Why GitHub would not see a span's delimiters where they stand.
function delimiterTrouble(text::AbstractString,
                          s::NamedTuple)::Union{String, Nothing}
    before = s.first > firstindex(text) ? text[prevind(text, s.first)] : '\n'
    closing = s.form === :code ? nextind(text, s.last) : s.last
    after = closing < lastindex(text) ? text[nextind(text, closing)] : '\n'
    isspace(before) || before in "([`*" ||
        return "a \$ after '$before' opens no math"
    (isletter(after) || isdigit(after)) &&
        return "a \$ before '$after' closes no math"
    s.form === :inline && !isempty(s.content) &&
        (isspace(first(s.content)) || isspace(last(s.content))) &&
        return "a space inside a delimiter"
    if '|' in s.content
        start = something(findprev('\n', text, s.first), 0) + 1
        startswith(lstrip(text[start:s.first]), '|') &&
            return "a | inside a table's cell"
    end
    return nothing
end

# What GitHub's Markdown would do to a span's content, written $…$.
function contentTrouble(text::AbstractString,
                        s::NamedTuple)::Union{String, Nothing}
    c = s.content
    '*' in c && return "a * that can pair as emphasis"
    previous = ' '
    for (k, ch) in pairs(c)
        if ch == '_'
            next = k < lastindex(c) ? c[nextind(c, k)] : ' '
            !(isletter(previous) || isdigit(previous)) && !isspace(next) &&
                return "an underscore after '$previous' that can open emphasis"
        elseif previous == '\\' && ch in punctuation
            return "a backslash before '$ch' that Markdown drops"
        end
        previous = (previous == '\\' && ch == '\\') ? ' ' : ch
    end
    ('<' in c || '>' in c) && return "a < or > that GitHub escapes twice"
    endswith(c, ')') && s.last < lastindex(text) &&
        text[nextind(text, s.last)] == ')' &&
        return "a ) before the closing \$ and after it"
    start = something(findprev('\n', text, s.first), 0) + 1
    before = replace(text[start:prevind(text, s.first)],
                     r"`[^`]*`" => "", r"^\s*\*\s" => "")
    isodd(count(r"(?<!\*)\*(?!\*)", before)) &&
        return "single-star emphasis around the span"
    return nothing
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    files = isempty(ARGS) ?
        [joinpath(dir, f) for dir in ("docs", joinpath("docs", "plans"))
         if isdir(dir) for f in readdir(dir) if endswith(f, ".md")] : ARGS
    total = 0
    for file in files
        for f in CheckMath.findings(read(file, String))
            global total += 1
            println(file, ":", f.line, ": ", f.reason, ": ", f.span)
        end
    end
    println(total, total == 1 ? " span" : " spans",
            " that GitHub would not typeset as written")
    exit(total == 0 ? 0 : 1)
end
