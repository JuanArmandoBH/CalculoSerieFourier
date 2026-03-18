from flask import Flask, render_template, request
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import io
import base64
from sympy import symbols, fourier_series, pi, sin, cos, Piecewise
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application
)

app = Flask(__name__)

transformations = standard_transformations + (implicit_multiplication_application,)
def integrar_rapido(expr, var, a, b):
    # Limpieza y compatibilidad
    expr = sp.simplify(expr)
    expr = sp.piecewise_fold(expr)
    expr = expr.replace(sp.Abs, lambda x: sp.sqrt(x**2))

    # Conversión robusta
    f_num = sp.lambdify(var, expr, "numpy")

    # Malla de integración
    xs = np.linspace(a, b, 2000)
    ys = f_num(xs)

    # Regla del trapecio
    h = xs[1] - xs[0]
    return h * (0.5*ys[0] + ys[1:-1].sum() + 0.5*ys[-1])



@app.route('/')
def index():
    return render_template('index.html')

@app.route("/procesar", methods=["POST"])
def procesar():
    funcion = request.form['funcion']

    # Normalizar texto
    funcion = funcion.lower()
    funcion = funcion.replace("sen", "sin")
    funcion = funcion.replace("tg", "tan")
    
    x = sp.symbols('x')
    
    try:
        f = parse_expr(
        funcion,
        transformations=transformations,
        local_dict={
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "abs": sp.Abs,
            "sign": sp.sign,
            "Piecewise": Piecewise,
            "pi": sp.pi
        }
    )
    except Exception as e:
        return render_template("index.html", error="La función no se pudo interpretar. Revisa tu sintaxis.")
    
    L_input = request.form['L']
    if L_input.lower() == "pi":
        L = float(np.pi)
    else:
        L = float(L_input)

    N = int(request.form['N'])

    # Cálculo de los coeficientes de Fourier
    a0 = (1.0/L) * integrar_rapido(f, x, -L, L)
    an = []
    bn = []
    for n in range(1, N+1):
        expr_an = f * sp.cos(n*sp.pi*x/L)
        expr_bn = f * sp.sin(n*sp.pi*x/L)

        an_val = (1.0/L) * integrar_rapido(f * sp.cos(n*sp.pi*x/L), x, -L, L)
        bn_val = (1.0/L) * integrar_rapido(f * sp.sin(n*sp.pi*x/L), x, -L, L)

        an.append(float(an_val))
        bn.append(float(bn_val))

    # detectar tipo de onda 
    tipo = "Personalizada"
    if f == sp.sin(x) or f == sp.cos(x):
        tipo = "Senoidal"
    elif "sign" in funcion:
        tipo = "Cuadrado"
    elif "abs" in funcion or "asin" in funcion:
        tipo = "Triangular"
    print("Tipo de onda detectada:", tipo)

    #Construcción de la serie de Fourier
    def serie_fourier(x_val):
            s = a0/2.0
            for n in range(1, N+1):
                s += an[n-1]*np.cos(n*np.pi*x_val/L) + bn[n-1]*np.sin(n*np.pi*x_val/L)
            return s
    # Convertir la serie a una función de numpy para graficar
    f_original = sp.lambdify(x, f, "numpy")   
    f_serie = np.vectorize(serie_fourier)  

    # valores de x
    x_vals = np.linspace(-L, L, 400)

    # graficar
    plt.plot(x_vals, f_original(x_vals), label="funcion original", color="blue")
    plt.plot(x_vals, f_serie(x_vals), label="Serie de Fourier", color="red", linestyle="--")
    plt.grid()
    plt.legend()
    plt.title("Aproximacion de la serie de Fourier")
    plt.show(block=True)

    # Guardar la gráfica en un objeto BytesIO
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    gafica_base64 = base64.b64encode(img.getvalue()).decode()
    plt.close()

    # Aquí iría la lógica para calcular la serie de Fourier
    return render_template(
    'resultado.html',
    funcion=funcion,
    L=L,
    N=N,
    tipo=tipo,
    a0=a0,
    an=an,
    bn=bn,
    grafica=gafica_base64
)

if __name__ == '__main__':
    app.run()