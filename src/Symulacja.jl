using GLMakie
using GLMakie.Makie.LinearAlgebra: norm

const NX, NY, NZ = 96, 48, 48
const C = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
    (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
    (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1))
const W = Float32.((1/3, ntuple(_->1/18, 6)..., ntuple(_->1/36, 12)...))
opp(i) = i == 1 ? 1 : iseven(i) ? i+1 : i-1

@inline @fastmath function feq(i, ρ, ux, uy, uz)
    cu = C[i][1]*ux + C[i][2]*uy + C[i][3]*uz
    W[i]*ρ*(1 + 3cu + 4.5f0*cu*cu - 1.5f0*(ux*ux+uy*uy+uz*uz))
end

# Układ danych: f[x,y,z,i] w płaskim wektorze, x najszybciej zmienne (SIMD po x).
# W x są dodatkowe warstwy 0 i NX+1 na wlot i wylot.
@inline idx(x, y, z, i) = x + 1 + (NX+2)*(y-1 + NY*(z-1 + NZ*(i-1)))
const LEN = (NX+2)*NY*NZ*19

function init(U)
    f = zeros(Float32, LEN)
    for i in 1:19, z in 1:NZ, y in 1:NY, x in 0:(NX+1)
        f[idx(x, y, z, i)] = feq(i, 1f0, U, 0f0, 0f0)
    end
    f
end

# połączenia płyn-model: (skąd, dokąd, waga siły)
function wall_links(solid)
    links = Tuple{Int,Int,Float32}[]
    for z in 1:NZ, y in 1:NY, x in 1:NX, i in 2:19
        solid[x, y, z] && continue
        a, b, c = x-C[i][1], mod1(y-C[i][2], NY), mod1(z-C[i][3], NZ)
        if 1 <= a <= NX && solid[a, b, c]
            j = opp(i)
            push!(links, (idx(x, y, z, j), idx(a, b, c, i), 2f0*C[j][1]))
        end
    end
    links
end

# Wpisuje warunki brzegowe do komórek modelu i warstw brzegowych, dzięki czemu
# główna pętla nie ma rozgałęzień. Zwraca siłę działającą na model.
function boundaries!(f, links, U)
    Fx = 0f0
    @inbounds for (from, to, w) in links             # odbicie
        Fx += w * f[from]
        f[to] = f[from]
    end
    @inbounds for i in 1:19
        if C[i][1] == 1                              # wlot
            v = feq(i, 1f0, U, 0f0, 0f0)
            for z in 1:NZ, y in 1:NY
                f[idx(0, y, z, i)] = v
            end
        elseif C[i][1] == -1                         # wylot
            for z in 1:NZ, y in 1:NY
                f[idx(NX+1, mod1(y-C[i][2], NY), mod1(z-C[i][3], NZ), i)] = f[idx(NX, y, z, i)]
            end
        end
    end
    Fx
end

# gęstość i prędkość z 19 populacji
@inline @fastmath function moments(q)
    ρ = +(q...)
    ux = (q[2]-q[3]) + (q[8]-q[9]) + (q[10]-q[11]) + (q[12]-q[13]) + (q[14]-q[15])
    uy = (q[4]-q[5]) + (q[8]-q[9]) - (q[10]-q[11]) + (q[16]-q[17]) + (q[18]-q[19])
    uz = (q[6]-q[7]) + (q[12]-q[13]) - (q[14]-q[15]) + (q[16]-q[17]) - (q[18]-q[19])
    r = 1/ρ
    ρ, ux*r, uy*r, uz*r
end

# jeden rząd komórek wzdłuż x; pętle po kierunkach rozwinięte makrami @nexprs
function row!(g, f, solid, src, dst, s0, ω)
    Base.Cartesian.@nexprs 19 i -> (a_i=src[i]; b_i=dst[i])
    @inbounds @simd ivdep for x in 1:NX
        Base.Cartesian.@nexprs 19 i -> (q_i = f[a_i+x])
        ρ, ux, uy, uz = moments(Base.Cartesian.@ntuple 19 q)
        s = solid[s0+x]
        Base.Cartesian.@nexprs 19 i -> begin
            v_i = @fastmath q_i - (q_i-feq(i, ρ, ux, uy, uz))*ω
            g[b_i+x] = ifelse(s, W[i], v_i)
        end
    end
end

function step!(g, f, solid, links, U, τ)
    Fx = boundaries!(f, links, U)
    Threads.@threads for z in 1:NZ
        for y in 1:NY
            src = ntuple(i -> idx(-C[i][1], mod1(y-C[i][2], NY), mod1(z-C[i][3], NZ), i), Val(19))
            dst = ntuple(i -> idx(0, y, z, i), Val(19))
            row!(g, f, solid, src, dst, NX*(y-1 + NY*(z-1)), 1/τ)
        end
    end
    Fx
end

# pole prędkości; liczone tylko do rysowania
function velocity!(vel, f, solid)
    Threads.@threads for z in 1:NZ
        for y in 1:NY, x in 1:NX
            _, ux, uy, uz = moments(ntuple(i -> f[idx(x, y, z, i)], Val(19)))
            vel[x, y, z] = solid[x, y, z] ? Vec3f(0) : Vec3f(ux, uy, uz)
        end
    end
end

# prędkość w punkcie p (interpolacja trójliniowa; środek komórki i leży w i-0.5)
function velocity(vel, p)
    q = clamp.(p .+ 0.5f0, 1f0, Vec3f(NX, NY, NZ))
    i = min.(floor.(Int, q), Vec(NX-1, NY-1, NZ-1))
    t = q .- i
    v = Vec3f(0)
    for c in 0:1, b in 0:1, a in 0:1
        w = (a == 1 ? t[1] : 1-t[1]) * (b == 1 ? t[2] : 1-t[2]) * (c == 1 ? t[3] : 1-t[3])
        v += w * vel[i[1]+a, i[2]+b, i[3]+c]
    end
    v
end

# ścieżki wiatru: każda kolumna to jedna kreska od punktu startowego,
# dopełniona NaN (NaN na końcu oddziela też kreski od siebie)
const LINE_STEP = 0.5f0     # długość odcinka w komórkach
const LINE_POINTS = 400     # maksymalna liczba punktów kreski
const SEEDS = vec([Vec3f(0.5, y, z) for y in 6:4:42, z in 6:4:42])

function trace(vel, solid, U)
    paths = fill(Point3f(NaN), LINE_POINTS, length(SEEDS))
    colors = zeros(Float32, LINE_POINTS, length(SEEDS))
    Threads.@threads for k in eachindex(SEEDS)
        p = SEEDS[k]
        for n in 1:(LINE_POINTS-1)
            all(0 .<= p .<= Vec(NX, NY, NZ)) || break
            solid[clamp.(ceil.(Int, p), 1, (NX, NY, NZ))...] && break
            v = velocity(vel, p)
            s = norm(v)
            s > 1f-4 || break
            paths[n, k] = Point3f(p)
            colors[n, k] = s/U
            m = velocity(vel, p + LINE_STEP/2 * v/s)   # metoda punktu środkowego
            norm(m) > 1f-4 || break
            p += LINE_STEP * m/norm(m)
        end
    end
    vec(paths), vec(colors)
end

const FRAME = 1/30          # co ile sekund odświeżać wykres

# Liczy tyle kroków, ile zmieści się w klatce, i przygotowuje dane do rysowania.
# Zwraca nowe tablice, bo okno może jeszcze czytać poprzednie.
function frame!(g, f, vel, solid, links, U)
    F = 0f0
    t = time()
    while time() - t < FRAME
        F = step!(g, f, solid, links, U, 0.56f0)
        f, g = g, f
    end
    velocity!(vel, f, solid)
    diff = ifelse.(solid, 0f0, abs.(norm.(vel) .- U))
    g, f, F, diff, trace(vel, solid, U)...
end

function main()
    # model: kula o promieniu 8
    solid = [(x-28)^2+(y-24)^2+(z-24)^2 <= 64 for x in 1:NX, y in 1:NY, z in 1:NZ]
    A = count(any(solid, dims=1))   # pole czołowe
    links = wall_links(solid)
    f = init(0.08f0)
    g = copy(f)
    vel = [s ? Vec3f(0) : Vec3f(0.08, 0, 0) for s in solid]

    fig = Figure(size=(1000, 700))
    title = Observable("Cd = -")
    data = Observable(zeros(Float32, NX, NY, NZ))
    ax = Axis3(fig[1, 1]; title, aspect=:data,
        limits=(0, NX, 0, NY, 0, NZ))
    deregister_interaction!(ax, :translation)   # bez przesuwania prawym przyciskiem
    hidedecorations!(ax; label=false, ticks=false, grid=false)   # bez liczb na osiach
    volume!(ax, data; algorithm=:absorption, absorption=4f0, transparency=true,
        colorrange=(0, 0.08),
        colormap=[(:blue, 0.0), (:cyan, 0.3), (:red, 1.0)])
    pts = [Point3f(I.I .- 0.5) for I in findall(solid)]
    meshscatter!(ax, pts; markersize=0.7, color=:gray)

    line_pts, line_colors = Observable.(trace(vel, solid, 0.08f0))
    wind = lines!(ax, line_pts; color=line_colors, colorrange=(0, 1.3),
        colormap=:turbo, linewidth=2)
    Colorbar(fig[1, 2], wind; label="prędkość wiatru / U")

    btn = Button(fig[2, 1], label="Start / Stop", tellwidth=false)
    poprawna(s) = (v=tryparse(Float32, s); v !== nothing && 0.02f0 <= v <= 0.1f0)
    tb = Textbox(fig[3, 1], stored_string="0.08", validator=poprawna,
        width=150, tellwidth=false)
    running = Observable(false)
    on(_ -> running[] = !running[], btn.clicks)
    display(fig)

    while events(fig).window_open[]
        if running[]
            U = parse(Float32, tb.stored_string[])
            # osobne zadanie: rysowanie w głównym wątku nie wstrzymuje obliczeń
            task = Threads.@spawn frame!($g, $f, $vel, $solid, $links, $U)
            g, f, F, diff, p, c = fetch(task)::Tuple{Vector{Float32},Vector{Float32},
                Float32,Array{Float32,3},Vector{Point3f},Vector{Float32}}
            data[] = diff
            line_pts[] = p
            line_colors[] = c
            title[] = "U = $U, Cd = $(round(F/(0.5f0*U^2*A), digits=2))"
        end
        sleep(0.001)                    # oddaje czas oknu
    end
end

main()
