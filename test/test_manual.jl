# The examples of the manual (docs/manual.md) run as written: every ```julia
# block, in order, in one fresh module, without an error. Their values are
# checked by hand when the manual is written; this keeps them running as the
# code changes.

@testset "the manual's examples run" begin
    manual = read(joinpath(@__DIR__, "..", "docs", "manual.md"), String)
    blocks = [m.captures[1] for m in eachmatch(r"```julia\n(.*?)```"s, manual)]
    @test !isempty(blocks)
    sandbox = Module(:ManualExamples)
    for (k, block) in enumerate(blocks)
        ran = try
            Base.include_string(sandbox, block, "docs/manual.md, block $k")
            true
        catch err
            @error "docs/manual.md, block $k" exception = (err,
                                                           catch_backtrace())
            false
        end
        @test ran
    end
end
