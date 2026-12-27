using GLMakie
using GLMakie.Makie.LinearAlgebra: cross, norm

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

# --- modele ---

const MODELS = joinpath(@__DIR__, "..", "modele")   # tu wrzuć pliki .stl
const SPHERE = "kula"
const FRONT = 20f0                    # x, w którym zaczyna się model
const MAX_SIZE = Vec3f(40, 20, 20)    # największy rozmiar modelu w komórkach

# kula o promieniu 8
sphere() = [(x-28)^2+(y-24)^2+(z-24)^2 <= 64 for x in 1:NX, y in 1:NY, z in 1:NZ]

# trójkąty z pliku STL
function load_stl(path)
    m = GLMakie.FileIO.load(path)
    ps = Makie.GeometryBasics.coordinates(m)
    [map(i -> Vec3f(ps[i]), Tuple(Makie.GeometryBasics.value.(t))) for t in Makie.GeometryBasics.faces(m)]
end

# obrót o 90° wokół osi 1, 2 lub 3
function rotate90(tris, axis)
    b, c = mod1(axis+1, 3), mod1(axis+2, 3)
    turn(v) = Vec3f(ntuple(k -> k == b ? -v[c] : k == c ? v[b] : v[k], 3))
    [turn.(t) for t in tris]
end

# skaluje model z zachowaniem proporcji i ustawia go w tunelu
function fit(tris)
    lo = reduce((a, t) -> min.(a, t...), tris; init=Vec3f(Inf))
    hi = reduce((a, t) -> max.(a, t...), tris; init=Vec3f(-Inf))
    size = hi - lo
    all(isfinite, size) && maximum(size) > 0 || error("plik nie zawiera poprawnego modelu")
    k = minimum(MAX_SIZE ./ max.(size, 1f-6*maximum(size)))
    shift = Vec3f(FRONT, NY/2, NZ/2) - k*Vec3f(lo[1], (lo[2]+hi[2])/2, (lo[3]+hi[3])/2)
    [map(v -> k*v + shift, t) for t in tris]
end

# Zamienia trójkąty na komórki. Wzdłuż każdej osi puszcza promienie przez środki
# komórek; wnętrze leży między kolejnymi przecięciami. O wyniku decyduje większość
# osi, więc drobne dziury w siatce nie psują modelu.
function voxelize(tris)
    dims = (NX, NY, NZ)
    votes = zeros(Int8, dims)
    thin = zeros(Bool, dims)          # ścianki cieńsze niż komórka
    for a in 1:3
        b, c = mod1(a+1, 3), mod1(a+2, 3)
        cell(i, j, k) = CartesianIndex(ntuple(d -> d == a ? i : d == b ? j : k, 3))
        # małe przesunięcie, żeby promień nie trafiał dokładnie w krawędzie
        eb, ec = 0.00137, 0.00271
        hits = [Float64[] for _ in 1:dims[b], _ in 1:dims[c]]
        for (p, q, r) in tris
            pb, pc, qb, qc, rb, rc = Float64.((p[b], p[c], q[b], q[c], r[b], r[c]))
            area = (qb-pb)*(rc-pc) - (qc-pc)*(rb-pb)
            area == 0 && continue
            js = max(1, floor(Int, min(pb,qb,rb))):min(dims[b], ceil(Int, max(pb,qb,rb))+1)
            ks = max(1, floor(Int, min(pc,qc,rc))):min(dims[c], ceil(Int, max(pc,qc,rc))+1)
            for k in ks, j in js
                u, v = j-0.5+eb, k-0.5+ec
                wq = ((u-pb)*(rc-pc) - (v-pc)*(rb-pb))/area
                wr = ((qb-pb)*(v-pc) - (qc-pc)*(u-pb))/area
                wq >= 0 && wr >= 0 && wq+wr <= 1 || continue
                push!(hits[j,k], p[a] + wq*(q[a]-p[a]) + wr*(r[a]-p[a]))
            end
        end
        for k in 1:dims[c], j in 1:dims[b]
            h = sort!(hits[j,k])
            isodd(length(h)) && continue              # dziura w siatce: oś nie głosuje
            for i in 1:dims[a]
                votes[cell(i,j,k)] += isodd(count(<(i-0.5), h)) ? 1 : -1
            end
            for n in 1:2:length(h)
                if floor(h[n]+0.5) == floor(h[n+1]+0.5)   # między nimi nie ma środka komórki
                    thin[cell(clamp(ceil(Int, (h[n]+h[n+1])/2), 1, dims[a]), j, k)] = true
                end
            end
        end
    end
    solid = (votes .> 0) .| thin
    any(solid) || error("model jest pusty")
    Array{Bool,3}(solid)
end

# gładka kula do wyświetlania (środek komórki i leży w i-0.5)
function sphere_mesh()
    m = Makie.GeometryBasics.normal_mesh(Makie.Tessellation(Sphere(Point3f(27.5, 23.5, 23.5), 8f0), 64))
    ps = Makie.GeometryBasics.coordinates(m)
    display_mesh([map(i -> Vec3f(ps[i]), Tuple(Makie.GeometryBasics.value.(t))) for t in Makie.GeometryBasics.faces(m)])
end

# siatka do wyświetlania; każda ściana ma własną normalną, więc krawędzie są ostre
function display_mesh(tris)
    GB = Makie.GeometryBasics
    ps = [Point3f(v) for t in tris for v in t]
    ns = Vec3f[]
    for (p, q, r) in tris
        n = cross(q-p, r-p)
        l = norm(n)
        append!(ns, fill(l > 0 ? n/l : Vec3f(0, 0, 1), 3))
    end
    GB.Mesh(ps, [GB.GLTriangleFace(3k-2, 3k-1, 3k) for k in eachindex(tris)]; normal=ns)
end

# stan początkowy przepływu wokół modelu
function setup(solid, U)
    f = init(U)
    vel = [s ? Vec3f(0) : Vec3f(U, 0, 0) for s in solid]
    (; solid, A=count(any(solid, dims=1)), links=wall_links(solid), f, g=copy(f), vel)
end

function main()
    (; solid, A, links, f, g, vel) = setup(sphere(), 0.08f0)

    fig = Figure(size=(1000, 700))
    title = Observable("Współczynnik oporu: -")
    data = Observable(zeros(Float32, NX, NY, NZ))
    ax = Axis3(fig[1, 1]; title, aspect=:data,
        limits=(0, NX, 0, NY, 0, NZ))
    deregister_interaction!(ax, :translation)   # bez przesuwania prawym przyciskiem
    hidedecorations!(ax; label=false, ticks=false, grid=false)   # bez liczb na osiach
    volume!(ax, data; algorithm=:absorption, absorption=4f0, transparency=true,
        colorrange=(0, 0.08),
        colormap=[(:blue, 0.0), (:cyan, 0.3), (:red, 1.0)])
    model = Observable(sphere_mesh())
    mesh!(ax, model; color=:gray, backlight=1f0)   # backlight: pliki STL miewają odwrócone ściany

    line_pts, line_colors = Observable.(trace(vel, solid, 0.08f0))
    wind = lines!(ax, line_pts; color=line_colors, colorrange=(0, 1.3),
        colormap=:turbo, linewidth=2)
    Colorbar(fig[1, 2], wind; label="prędkość powietrza / prędkość wiatru na wlocie")

    btn = Button(fig[2, 1], label="Start / Stop", tellwidth=false)
    poprawna(s) = (v=tryparse(Float32, s); v !== nothing && 0.02f0 <= v <= 0.1f0)
    tb = Textbox(fig[3, 1], stored_string="0.08", validator=poprawna,
        width=150, tellwidth=false)
    running = Observable(false)
    on(_ -> running[] = !running[], btn.clicks)

    # wybór modelu: lista z folderu modele/ albo plik .stl upuszczony na okno
    row = GridLayout(fig[4, 1], tellwidth=false)
    isstl(p) = endswith(lowercase(p), ".stl")
    files = isdir(MODELS) ? filter(isstl, readdir(MODELS; join=true)) : String[]
    options = [(SPHERE, SPHERE); [(basename(p), p) for p in files]]
    Label(row[1, 1], "Model:")
    menu = Menu(row[1, 2]; options, default=SPHERE, width=250)
    status = Observable("Przeciągnij plik .stl na okno, aby go dodać")
    Label(fig[5, 1], status, tellwidth=false)

    # zmiany wykonuje pętla główna, żeby nie ruszać danych w trakcie obliczeń
    tris = nothing                    # trójkąty bieżącego modelu (nothing = kula)
    todo = Function[]
    on(menu.selection) do path
        path === nothing || push!(todo, () -> path == SPHERE ? nothing : load_stl(path))
    end
    for (k, name) in enumerate(("X", "Y", "Z"))
        b = Button(row[1, 2+k], label="Obróć $name")
        on(_ -> push!(todo, () -> tris === nothing ? nothing : rotate90(tris, k)), b.clicks)
    end
    on(events(fig).dropped_files) do dropped
        for p in filter(isstl, dropped)
            any(o -> o[2] == p, options) || push!(options, (basename(p), p))
            menu.options[] = copy(options)
            menu.i_selected[] = findfirst(o -> o[2] == p, options)
        end
    end
    display(fig)

    while events(fig).window_open[]
        while !isempty(todo)
            try
                new = popfirst!(todo)()
                fitted = new === nothing ? nothing : fit(new)
                s = new === nothing ? sphere() : voxelize(fitted)
                U = parse(Float32, tb.stored_string[])
                (; solid, A, links, f, g, vel) = setup(s, U)
                tris = new
                model[] = new === nothing ? sphere_mesh() : display_mesh(fitted)
                data[] = zeros(Float32, NX, NY, NZ)
                line_pts[], line_colors[] = trace(vel, solid, U)
                title[] = "Współczynnik oporu: -"
                status[] = "Model wczytany ($(count(solid)) komórek)"
            catch e
                status[] = "Nie udało się wczytać modelu: " * first(sprint(showerror, e), 100)
            end
        end
        if running[]
            U = parse(Float32, tb.stored_string[])
            # osobne zadanie: rysowanie w głównym wątku nie wstrzymuje obliczeń
            task = Threads.@spawn frame!($g, $f, $vel, $solid, $links, $U)
            g, f, F, diff, p, c = fetch(task)::Tuple{Vector{Float32},Vector{Float32},
                Float32,Array{Float32,3},Vector{Point3f},Vector{Float32}}
            data[] = diff
            line_pts[] = p
            line_colors[] = c
            title[] = "Prędkość wiatru: $U, współczynnik oporu: $(round(F/(0.5f0*U^2*A), digits=2))"
        end
        sleep(0.001)                    # oddaje czas oknu
    end
end

main()
