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
    SavageHutterEquations1D(; gravity, H0 = zero(gravity), ϵ, φ, δ,
                            threshold_limiter = nothing, threshold_wet = nothing,
                            threshold_partially_wet = nothing,
                            threshold_desingularization = nothing)

Savage-Hutter equations for the gravity-driven flow of a finite mass of cohesionless granular
material down a rough incline in one space dimension. In the dimensionless, conservative form
of Tai et al. (2002) the equations are given by
```math
\begin{aligned}
  \frac{\partial h}{\partial t} + \frac{\partial}{\partial x}(h v) &= 0 \\
  \frac{\partial}{\partial t}(h v) + \frac{\partial}{\partial x}\left(h v^2 + \frac{\beta}{2}h^2\right)
  &= h \left(\sin\zeta - \operatorname{sgn}(v) \tan\delta \max\left(0, \cos\zeta + \kappa v^2\right)\right)
\end{aligned}
```
with ``\beta = \epsilon \cos\zeta K``. The unknown quantities are the avalanche thickness ``h``
(measured normal to the bed) and the downslope velocity ``v``. The coordinate ``x`` is the arc
length along the avalanche track, ``\zeta(x)`` is the local inclination angle of the track,
``\kappa = -\partial \zeta / \partial x`` its curvature and ``\epsilon`` the aspect ratio of the
characteristic thickness to the characteristic length of the avalanche.

The granular material is modeled as a Mohr-Coulomb material with internal friction angle ``\varphi``
and basal friction angle ``\delta``. The earth pressure coefficient ``K`` switches between an
active (expanding flow) and a passive (contracting flow) state
```math
K = \begin{cases}
  K_{act}, & \partial v / \partial x \ge 0, \\
  K_{pass}, & \partial v / \partial x < 0,
\end{cases}
\qquad
K_{act/pass} = 2 \sec^2\varphi \left(1 \mp \sqrt{1 - \cos^2\varphi \sec^2\delta}\right) - 1.
```

In addition to the unknowns, the inclination angle ``\zeta`` and the velocity gradient
``\partial v / \partial x`` are stored as auxiliary variables in the solution vector `u`. These
variables have no flux and are not limited. The velocity gradient must be updated by the user, e.g.,
in a stage callback, to select the correct earth pressure coefficient.
The source terms are provided by [`SourceTermSavageHutter`](@ref), which takes the curvature
``\kappa(x)`` of the avalanche track as a function.

The thresholds `threshold_limiter`, `threshold_wet`, `threshold_partially_wet` and
`threshold_desingularization` have the same meaning as for the [`ShallowWaterEquations1D`](@ref).
In particular, [`PositivityPreservingLimiterShallowWater`](@ref) applies a velocity desingularization
after limiting the avalanche thickness. For `Float64` no threshold needs to be passed. For other
number formats `threshold_partially_wet` and `threshold_desingularization` must be provided.

!!! warning "Experimental code"
    This is an experimental feature and may change in future releases.

References for the Savage-Hutter equations and the notation used here:
- Stuart B. Savage, Kolumban Hutter (1989)
  The motion of a finite mass of granular material down a rough incline
  [DOI: 10.1017/S0022112089000340](https://doi.org/10.1017/S0022112089000340)
- Yih-Chin Tai, Sebastian Noelle, J. M. N. T. Gray, Kolumban Hutter (2002)
  Shock-capturing and front-tracking methods for granular avalanches
  [DOI: 10.1006/jcph.2001.6946](https://doi.org/10.1006/jcph.2001.6946)
- Abdullah Shah, M. Naveed Zafar, Yulong Du, Li Yuan (2022)
  Numerical solution of the Savage-Hutter equations for granular avalanche flow using the
  discontinuous Galerkin method
  [arXiv: 2205.05161](https://arxiv.org/abs/2205.05161)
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
    # `threshold_desingularization` used in the velocity desingularization procedure, to avoid
    # division by small numbers. Default in double precision is 1e-10.
    threshold_desingularization::RealT
end

# Allow for flexibility to set the gravitational acceleration within an elixir depending on the
# application where `gravity=1.0` or `gravity=9.81` are common values.
# The reference total water height H0 defaults to 0.0 but is used for the "lake-at-rest"
# well-balancedness test cases.
# Strict default values for thresholds that performed well in many numerical experiments
function SavageHutterEquations1D(; gravity, H0 = zero(gravity), ϵ, φ, δ,
                                       threshold_limiter = nothing,
                                       threshold_wet = nothing,
                                       threshold_partially_wet = nothing,
                                       threshold_desingularization = nothing)
    T = promote_type(typeof(gravity), typeof(H0), typeof(ϵ), typeof(φ), typeof(δ))
    if threshold_limiter === nothing
        threshold_limiter = 500 * eps(T)
    end
    if threshold_wet === nothing
        threshold_wet = 5 * eps(T)
    end
    if threshold_partially_wet === nothing
        threshold_partially_wet = default_threshold_partially_wet(T)
    end
    if threshold_desingularization === nothing
        threshold_desingularization = default_threshold_desingularization(T)
    end
    # Construct the standard SWE for dispatch. Even though the `basic_swe` already store the 
    # gravity constant and the total water height, we store an extra copy in 
    # `SavageHutterEquations1D` for convenience.

    SavageHutterEquations1D(gravity, H0, ϵ, φ, δ, threshold_limiter,
                                  threshold_wet, threshold_partially_wet,
                                  threshold_desingularization)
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

# Active and passive earth pressure coefficient, depending on whether the flow is expanding
# (`dv >= 0`) or contracting (`dv < 0`)
@inline function earth_pressure_coefficient(dv, equations::SavageHutterEquations1D)
    (; φ, δ) = equations
    # TODO: The argument of the square root sometimes becomes slightly negative
    # even though it should be zero!
    root = sqrt(max(0, 1 - cos(φ)^2 * sec(δ)^2))
    if dv >= 0
        return 2 * sec(φ)^2 * (1 - root) - 1
    else
        return 2 * sec(φ)^2 * (1 + root) - 1
    end
end

# Calculate 1D flux for a single point
# Note, the auxiliary variables `ζ` and `v_x` have no flux
@inline function Trixi.flux(u, orientation::Integer, equations::SavageHutterEquations1D)
    h, h_v, ζ, v_x = u
    v = velocity(u, equations)

    K = earth_pressure_coefficient(v_x, equations)
    β = equations.ϵ * cos(ζ) * K

    f1 = h_v
    f2 = h_v * v + 0.5f0 * β * h^2

    return SVector(f1, f2, zero(eltype(u)), zero(eltype(u)))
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
    K = earth_pressure_coefficient(v_x, equations)

    β = equations.ϵ * cos(ζ) * K  
    c = sqrt(β * h)

    return (abs(v) + c,)
end

# Calculate estimates for minimum and maximum wave speeds for HLL-type fluxes
@inline function Trixi.max_abs_speed_naive(u_ll, u_rr, orientation::Integer,
                                           equations::SavageHutterEquations1D)
    h_ll, _, ζ_ll, v_x_ll = u_ll
    h_rr, _, ζ_rr, v_x_rr = u_rr
    v_ll = velocity(u_ll, equations)
    v_rr = velocity(u_rr, equations)

    # Active and passive earth pressure coefficients on the left and right, depending on
    # whether the flow is contracting or expanding, consistent with `Trixi.flux`
    K_ll = earth_pressure_coefficient(v_x_ll, equations)
    K_rr = earth_pressure_coefficient(v_x_rr, equations)

    β_ll = equations.ϵ * cos(ζ_ll) * K_ll
    β_rr = equations.ϵ * cos(ζ_rr) * K_rr

    c_ll = sqrt(β_ll * h_ll)
    c_rr = sqrt(β_rr * h_rr)

    return max(abs(v_ll), abs(v_rr)) + max(c_ll, c_rr)
end

@doc raw"""
    SourceTermSavageHutter(curvature)

Source terms for the [`SavageHutterEquations1D`](@ref) and [`SavageHutterEquations2D`](@ref).
They consist of the gravitational driving force along the inclined avalanche track and the
Coulomb basal friction, including the centrifugal contribution of the track curvature to the
normal pressure at the base.

The function `curvature(x)` returns the local curvature ``\kappa = -\partial \zeta / \partial x``
of the avalanche track at position `x`. It must be consistent with the inclination angle ``\zeta``
set in the initial condition. For a plane chute use `curvature = x -> 0.0`.

The velocities are computed with the same desingularization as in
[`PositivityPreservingLimiterShallowWater`](@ref) to avoid division by small avalanche thicknesses.

!!! warning "Experimental code"
    This is an experimental feature and may change in future releases.
"""
struct SourceTermSavageHutter{F <: Function}
    curvature::F
end

@inline function (source::SourceTermSavageHutter)(u, x, t,
                                                  equations::SavageHutterEquations1D)
    h, h_v, ζ, _ = u
    (; δ, threshold_desingularization) = equations

    # Desingularized velocity to avoid division by small avalanche thicknesses
    v = 2 * h * h_v / (h^2 + max(h^2, threshold_desingularization))

    κ = source.curvature(x)

    # Gravitational driving force and Coulomb basal friction with curvature contribution
    s_x = h * sin(ζ) - h * sign(v) * tan(δ) * max(0, cos(ζ) + κ * v^2)

    z = zero(eltype(u))
    return SVector(z, s_x, z, z)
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
