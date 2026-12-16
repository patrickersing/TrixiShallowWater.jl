# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

#= TODO:
- It is a remaining question how to assign K properly. What is a good way to evalute du/dx?
    -> We can compute the gradients with Du?
- What variables do we store? b, ζ, v_x? Should we prescribe ζ, v_x or compute them? 
      -> Typically ζ is always given directly, so it's not necessary to presrcibe b, but would be
        nice to have it for plotting.
- Not well-balanced currently. Especially with RK steps this is difficult. Also might require HR.
- Decision: Curvilinear vs Cartesian coordinates? Include curvature?
- How to define K in 2D. Most formulations assume x -> main direction of flow.
=#

@doc raw"""
    SavageHutterEquations1D
"""
struct SavageHutterEquations1D{RealT <: Real} <:
       Trixi.AbstractShallowWaterEquations{1, 4}
    gravity::RealT # gravitational constant
    H0::RealT      # constant "lake-at-rest" total water height
    ϵ::RealT    # L / H aspect ratio of characteristic thickness H to longitudinal extent L
    φ::RealT    # internal friction angle of granular material
    δ::RealT    # friction angle between avalanche and base
    # `threshold_limiter` used in `PositivityPreservingLimiterShallowWater` on water height,
    # as a (small) shift on the initial condition and cutoff before the next time step.
    # Default is 500*eps() which in double precision is ≈1e-13.
    threshold_limiter::RealT
    # `threshold_wet` applied on water height to define when the flow is "wet"
    # before calculating the numerical flux.
    # Default is 5*eps() which in double precision is ≈1e-15.
    threshold_wet::RealT
    # `threshold_partially_wet` used in `IndicatorHennemannGassnerShallowWater` on the water height 
    # to define "partially wet" elements. Those elements are calculated with a pure FV method to 
    # ensure well-balancedness. Default in double precision is 1e-4. 
    threshold_partially_wet::RealT
end

# Allow for flexibility to set the gravitational constant within an elixir depending on the
# application where `gravity_constant=1.0` or `gravity_constant=9.81` are common values.
# The reference total water height H0 defaults to 0.0 but is used for the "lake-at-rest"
# well-balancedness test cases.
# Strict default values for thresholds that performed well in many numerical experiments
function SavageHutterEquations1D(; gravity_constant, H0 = zero(gravity_constant), ϵ, φ, δ,
                                       threshold_limiter = nothing,
                                       threshold_wet = nothing,
                                       threshold_partially_wet = nothing)
    T = promote_type(typeof(gravity_constant), typeof(H0), typeof(ϵ), typeof(φ), typeof(δ))
    if threshold_limiter === nothing
        threshold_limiter = 500 * eps(T)
    end
    if threshold_wet === nothing
        threshold_wet = 5 * eps(T)
    end
    if threshold_partially_wet === nothing
        threshold_partially_wet = default_threshold_partially_wet(T)
    end
    # Construct the standard SWE for dispatch. Even though the `basic_swe` already store the 
    # gravity constant and the total water height, we store an extra copy in 
    # `SavageHutterEquations1D` for convenience.

    SavageHutterEquations1D(gravity_constant, H0, ϵ, φ, δ, threshold_limiter,
                                  threshold_wet, threshold_partially_wet)
end

Trixi.have_nonconservative_terms(::SavageHutterEquations1D) = False()

function Trixi.varnames(::typeof(cons2cons), ::SavageHutterEquations1D)
    ("h", "h_v", "ζ", "v_x")
end
# Note, we use the total water height, H = h + b, as the first primitive variable for easier
# visualization and setting initial conditions
function Trixi.varnames(::typeof(cons2prim), ::SavageHutterEquations1D)
    ("H", "v", "ζ", "v_x")
end


"""
    boundary_condition_slip_wall(u_inner, orientation_or_normal, x, t, surface_flux_function,
                                  equations::SavageHutterEquations1D)

Create a boundary state by reflecting the normal velocity component and keep
the tangential velocity component unchanged. The boundary water height is taken from
the internal value.

For details see Section 9.2.5 of the book:
- Eleuterio F. Toro (2001)
  Shock-Capturing Methods for Free-Surface Shallow Flows
  1st edition
  ISBN 0471987662
"""
@inline function Trixi.boundary_condition_slip_wall(u_inner, orientation_or_normal,
                                                    direction,
                                                    x, t,
                                                    surface_flux_function,
                                                    equations::SavageHutterEquations1D)
    # This can not be dispatched, when Flux Hydrostactic reconstruction is used
    # create the "external" boundary solution state
    u_boundary = SVector(u_inner[1],
                         -u_inner[2],
                         u_inner[3],
                         u_inner[4])

    # calculate the boundary flux
    if iseven(direction) # u_inner is "left" of boundary, u_boundary is "right" of boundary
        flux = surface_flux_function(u_inner, u_boundary, orientation_or_normal,
                                     equations)
    else # u_boundary is "left" of boundary, u_inner is "right" of boundary
        flux = surface_flux_function(u_boundary, u_inner, orientation_or_normal,
                                     equations)
    end

    return flux
end

# Calculate 1D flux for a single point
# Note, the bottom topography has no flux
# @inline function Trixi.flux(u, orientation::Integer,
#                             equations::SavageHutterEquations1D)
#     return Trixi.flux(u, orientation,
#                       equations.basic_swe)
# end

# Maybe assume smooth bottom topography to avoid computing the curvature term b_xx



@inline function Trixi.flux_wintermeyer_etal(u_ll, u_rr, orientation::Integer,
                                           equations::SavageHutterEquations1D)
    # Unpack left and right state
    h_ll, h_v_ll, ζ_ll, v_x_ll = u_ll
    h_rr, h_v_rr, ζ_rr, v_x_rr = u_rr

    # Get the velocities on either side
    v_ll = velocity(u_ll, equations)
    v_rr = velocity(u_rr, equations)

    # Average each factor of products in flux
    v_avg = 0.5 * (v_ll + v_rr)

    # active and passive earth pressure coefficients (depending the flow is contracting or expanding)
    # TODO: This sometimes throws negative values even though it should be zero!
    if 0.5 * (v_x_ll + v_x_rr) >= 0
        K = 2 * sec(equations.φ)^2 * (1 - √(max(0.0, 1 - cos(equations.φ)^2 * sec(equations.δ)^2))) - 1
    else
        K = 2 * sec(equations.φ)^2 * (1 + √(max(0.0, 1 - cos(equations.φ)^2 * sec(equations.δ)^2))) - 1
    end

    β = equations.ϵ * cos((ζ_ll + ζ_rr)/2) * K  
    # It is a bit unclear how this should be evaluated correctly, so for now we just do this simple average
    p_avg = 0.5 * β * h_ll * h_rr
    # Calculate fluxes depending on orientation
    f1 = 0.5 * (h_v_ll + h_v_rr)
    f2 = f1 * v_avg + p_avg

    return SVector(f1, f2, 0, 0)
end


# Specialized `DissipationLocalLaxFriedrichs` to avoid spurious dissipation in the bottom topography
@inline function (dissipation::DissipationLocalLaxFriedrichs)(u_ll, u_rr,
                                                              orientation_or_normal_direction,
                                                              equations::SavageHutterEquations1D)
    λ = dissipation.max_abs_speed(u_ll, u_rr, orientation_or_normal_direction,
                                    equations)
    diss = -0.5 * λ * (u_rr - u_ll)
    return SVector(diss[1], diss[2], zero(eltype(u_ll)), zero(eltype(u_ll)))
end

# Do the speed estimate require changes?
@inline function Trixi.max_abs_speeds(u, equations::SavageHutterEquations1D)
    h = waterheight(u, equations)
    v = velocity(u, equations)
    ζ = u[3]
    v_x = u[4]

    # active and passive earth pressure coefficients (depending the flow is contracting or expanding)
    if v_x >= 0
        K = 2 * sec(equations.φ)^2 * (1 - √(max(0.0, 1 - cos(equations.φ)^2 * sec(equations.δ)^2))) - 1
    else
        K = 2 * sec(equations.φ)^2 * (1 + √(max(0.0, 1 - cos(equations.φ)^2 * sec(equations.δ)^2))) - 1
    end

    β = equations.ϵ * cos(ζ) * K  
    c = sqrt(β * h)

    return (abs(v) + c,)
end

# Calculate estimates for minimum and maximum wave speeds for HLL-type fluxes
@inline function Trixi.max_abs_speed_naive(u_ll, u_rr, orientation::Integer,
                                           equations::SavageHutterEquations1D)
    h_ll = waterheight(u_ll, equations)
    v_ll = velocity(u_ll, equations)
    h_rr = waterheight(u_rr, equations)
    v_rr = velocity(u_rr, equations)
    ζ_ll  = u_ll[3]
    ζ_rr  = u_rr[3]
    
    # active and passive earth pressure coefficients (depending the flow is contracting or expanding)
    if 0.5 * (u_ll[4] + u_rr[4]) >= 0
        K = 2 * sec(equations.φ)^2 * (1 - √(max(0.0, 1 - cos(equations.φ)^2 * sec(equations.δ)^2))) - 1
    else
        K = 2 * sec(equations.φ)^2 * (1 + √(max(0.0, 1 - cos(equations.φ)^2 * sec(equations.δ)^2))) - 1
    end

    β = equations.ϵ * cos((ζ_ll + ζ_rr)/2) * K  # It is a bit unclear how this should be evaluated correctly

    c_ll = sqrt(β * h_ll)
    c_rr = sqrt(β * h_rr)

    return max(abs(v_ll), abs(v_rr)) + max(c_ll, c_rr)
end

@inline function source_term_sh(u, x, t, equations)
    h, h_v, ζ, _ = u

    v = velocity(u, equations)

    if h<= equations.threshold_limiter
        h = equations.threshold_limiter
        h_v = zero(h_v)
        v = 0.0
    end
    if x[1] < 17.5
        s_x = h*sin(ζ)- h * sign(v) * tan(equations.δ) * max(0, cos(ζ))
    else
        s_x = h*sin(ζ)- h * sign(v) * tan(equations.δ) * max(0, cos(ζ) + 35/180*π/4*v^2) 
    end
    return(0, s_x, 0, 0) 
end

# Helper function to extract the velocity vector from the conservative variables
@inline function Trixi.velocity(u, equations::SavageHutterEquations1D)
    h, h_v, _, _ = u

    v = h_v / h
    
    return v
end

# TODO: not sure what to output as prim
# Convert conservative variables to primitive
@inline function Trixi.cons2prim(u, equations::SavageHutterEquations1D)
    h, _, ζ, v_x = u

    v = velocity(u, equations)
    return SVector(h, v, ζ, v_x)
end

# TODO: this is only a placeholder
# Convert conservative variables to entropy
# Note, only the first two are the entropy variables, the third entry still
# just carries the bottom topography values for convenience
@inline function Trixi.cons2entropy(u, equations::SavageHutterEquations1D)
    h, h_v, _, _ = u

    v = velocity(u, equations)

    w1 = equations.gravity * (h) - 0.5 * v^2
    w2 = v

    return SVector(w1, w2, w2, w2)
end

# Convert primitive to conservative variables
@inline function Trixi.prim2cons(prim, equations::SavageHutterEquations1D)
    h, v, ζ, v_x = prim

    h_v = h * v

    return SVector(h, h_v, ζ, v_x)
end

@inline function Trixi.waterheight(u, equations::SavageHutterEquations1D)
    return u[1]
end

@inline function Trixi.pressure(u, equations::SavageHutterEquations1D)
    return Trixi.pressure(u,
                          equations.basic_swe)
end

@inline function Trixi.waterheight_pressure(u, equations::SavageHutterEquations1D)
    return 0.5*u[1]^3
end


end # @muladd
