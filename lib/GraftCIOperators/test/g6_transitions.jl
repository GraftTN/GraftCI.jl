@testset "G6 matrix-free cross-sector compiled transitions" begin
    # Explicit source/destination spaces share the same global mode order;
    # only the fixed-charge sector changes.
    source = ConfigSpace(0, 1, BathReference(Bool[]), 0,
                         StrictChargeTransfer(0))
    destination = ConfigSpace(0, 1, BathReference(Bool[]), 1,
                              StrictChargeTransfer(0))
    create = compile_transition(source, destination, (Create(1),))
    @test create isa CompiledTransition
    @test size(create) == (1, 1)
    @test :matrix ∉ fieldnames(CompiledTransition)
    x = [1.0]
    y = zeros(Float64, 1)
    mul!(y, create, x)
    @test y == [1.0]
    @test transition_source_norms(create, reshape(x, :, 1)) ≈ [1.0]

    # Independent raw-bit CAR oracle: |0> -> f†|0> has unit phase and lands
    # in the unique destination state.
    raw = apply_rightmost_first(big(0), (Create(1),))
    @test raw == (big(1), 1.0)
    @test GraftCIBasis.rank(destination, raw[1]) == 1

    # A wrong charge direction is rejected before a transition kernel is
    # published; zero-source behavior is tested on a valid removal edge.
    @test_throws ArgumentError compile_transition(source, destination,
                                                   (Annihilate(1),))
    removal_source = ConfigSpace(0, 2, BathReference(Bool[]), 1,
                                 StrictChargeTransfer(0))
    removal_destination = ConfigSpace(0, 2, BathReference(Bool[]), 0,
                                      StrictChargeTransfer(0))
    zero = compile_transition(removal_source, removal_destination,
                              (Annihilate(1),))
    zero_input = ComplexF64[0, 1] # only |mode2>, so c_1 source is exactly zero
    zero_output = fill(2.0 + 0im, length(removal_destination))
    mul!(zero_output, zero, zero_input, 1.0, 0.0)
    @test zero_output == [0.0 + 0im]
    @test transition_source_norms(zero, reshape(zero_input, :, 1)) == [0.0]

    # Block source actions preserve exact column order and source norms.
    source2 = ConfigSpace(0, 2, BathReference(Bool[]), 1,
                          StrictChargeTransfer(0))
    destination2 = ConfigSpace(0, 2, BathReference(Bool[]), 2,
                               StrictChargeTransfer(0))
    block_transition = compile_transition(source2, destination2, (Create(2),))
    block = ones(ComplexF64, length(source2), 2)
    block_output = zeros(ComplexF64, length(destination2), 2)
    mul!(block_output, block_transition, block)
    expected = zeros(ComplexF64, length(destination2), 2)
    for (column, state) in enumerate(configurations(source2))
        raw_state = configuration_bitpattern(state)
        output = apply_rightmost_first(raw_state, (Create(2),))
        output === nothing && continue
        row = GraftCIBasis.rank(destination2, output[1])
        row == 0 || (expected[row, :] .+= output[2])
    end
    @test block_output == expected
    @test transition_source_norms(block_transition, block) ≈
          [norm(view(expected, :, j)) for j in axes(expected, 2)]

    @test_throws DimensionMismatch mul!(zeros(2), create, x)
    @test_throws DimensionMismatch mul!(zeros(1), create, zeros(2))
    @test_throws ArgumentError mul!(x, create, x)
    @test_throws DimensionMismatch transition_source_norms(create, zeros(2, 1))
    @test_throws ArgumentError mul!(zeros(1), create, x, NaN, 0.0)
    @test_throws ArgumentError mul!(zeros(1), create, x, 1.0, Inf)

    # Mode ranges and global-order identities are preflighted before any
    # incoming transition kernel is published.
    @test_throws ArgumentError compile_transition(source, destination,
                                                   (Create(0),))
    @test_throws ArgumentError compile_transition(source, destination,
                                                   (Create(2),))
    different_modes = ConfigSpace(1, 1, BathReference([false]), 1,
                                  StrictChargeTransfer(0))
    @test_throws ArgumentError compile_transition(source, different_modes,
                                                   (Create(1),))
end

@testset "G6 transition ActionPolicy, workspace ownership, and exact modes" begin
    source = ConfigSpace(0, 2, BathReference(Bool[]), 1,
                         StrictChargeTransfer(0))
    destination = ConfigSpace(0, 2, BathReference(Bool[]), 2,
                              StrictChargeTransfer(0))
    transition = compile_transition(source, destination, (Create(2),))
    x = ComplexF64[1, 2]
    # Reserve both the vector and two-column block widths in one reusable
    # workspace; block capacity is part of the ownership contract.
    serial = action_workspace(transition, 2; policy=ActionPolicy(SerialRows(), 1))
    threaded_threads = max(1, min(Base.Threads.nthreads(), 2))
    threaded = action_workspace(transition, 2;
                                policy=ActionPolicy(ThreadedRows(), threaded_threads))
    @test serial.policy.execution_mode isa SerialRows
    @test threaded.policy.execution_mode isa ThreadedRows
    @test threaded.policy.thread_count == threaded_threads

    y_serial = zeros(ComplexF64, length(destination))
    y_threaded = similar(y_serial)
    mul!(y_serial, transition, x, 1.0, 0.0, serial)
    mul!(y_threaded, transition, x, 1.0, 0.0, threaded)
    @test y_threaded == y_serial

    X = ComplexF64[1 2; 3 4]
    Y_serial = zeros(ComplexF64, length(destination), size(X, 2))
    Y_threaded = similar(Y_serial)
    mul!(Y_serial, transition, X, 1.0, 0.0, serial)
    mul!(Y_threaded, transition, X, 1.0, 0.0, threaded)
    @test Y_threaded == Y_serial

    # A workspace is destination-owned and cannot be reused by another
    # transition, nor entered while another owner holds its gate.
    other = compile_transition(source, destination, (Create(1),))
    wrong = action_workspace(other)
    @test_throws ArgumentError mul!(zeros(ComplexF64, length(destination)),
                                   transition, x, 1.0, 0.0, wrong)
    @test Base.trylock(serial.gate)
    serial.owner = current_task()
    try
        @test_throws ArgumentError mul!(zeros(ComplexF64, length(destination)),
                                       transition, x, 1.0, 0.0, serial)
    finally
        serial.owner = nothing
        Base.unlock(serial.gate)
    end

    # Invalid scalar coefficients fail before touching the destination.
    untouched = fill(7.0 + 2im, length(destination))
    before = copy(untouched)
    @test_throws ArgumentError mul!(untouched, transition, x, NaN, 0.0, serial)
    @test untouched == before
    @test_throws ArgumentError mul!(untouched, transition, x, 1.0, Inf, serial)
    @test untouched == before
end

@testset "G6 Hamiltonian ActionPolicy beta-zero overwrite and beta semantics" begin
    space = ConfigSpace(0, 2, BathReference(Bool[]), 1,
                        StrictChargeTransfer(0))
    hamiltonian = compile_hamiltonian(space, [
        NormalizedFermionMonomial(2.0, (Annihilate(1), Create(1)))])
    x = ComplexF64[1, 2]
    serial = action_workspace(hamiltonian, 1;
                              policy=ActionPolicy(SerialRows(), 1))
    threaded = action_workspace(hamiltonian, 1;
                                policy=ActionPolicy(ThreadedRows(), 1))
    y_serial = fill(ComplexF64(NaN), length(space))
    y_threaded = fill(ComplexF64(NaN), length(space))
    mul!(y_serial, hamiltonian, x, 1.0, 0.0, serial)
    mul!(y_threaded, hamiltonian, x, 1.0, 0.0, threaded)
    @test all(isfinite, y_serial)
    @test y_threaded == y_serial
    @test y_serial == ComplexF64[2, 0]

    retained_serial = ones(ComplexF64, length(space))
    retained_threaded = copy(retained_serial)
    mul!(retained_serial, hamiltonian, x, 1.0, 2.0, serial)
    mul!(retained_threaded, hamiltonian, x, 1.0, 2.0, threaded)
    @test retained_threaded == retained_serial
    @test retained_serial == ComplexF64[4, 2]
end
