import matplotlib.pyplot as plt
import numpy as np

def plot_potential_curve(potential_values, output_path=None):
    """
    Plot the relaxation curve: Potential Energy over iterations.
    """
    if not potential_values:
        print("No potential values to plot.")
        return
        
    plt.figure(figsize=(8, 5))
    iterations = list(potential_values.keys())
    potentials = list(potential_values.values())
    
    plt.plot(iterations, potentials, marker='o', color='#1f77b4', linewidth=2, markersize=4)
    plt.title('System Potential Energy Relaxation', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Iteration Number', fontsize=12)
    plt.ylabel('Total Potential Energy (Arbitrary Units)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300)
        print(f"Saved potential curve plot to {output_path}")
    else:
        plt.show()
    plt.close()

def plot_comparison_z(data, output_path=None):
    """
    Plot 1D comparison of simulated charge distribution vs. Legendre analytical distribution along Z axis.
    """
    plt.figure(figsize=(10, 6))
    
    # Sort data by z coordinate for smooth plotting
    sorted_data = data.sort_values(by='z')
    
    plt.scatter(sorted_data['z'], sorted_data['charge'], s=3, color='#e377c2', alpha=0.5, label='Simulated (GD)')
    plt.plot(sorted_data['z'], sorted_data['analytical_scaled'], color='#1f77b4', linewidth=2.5, label='Legendre Series (Analytical)')
    
    plt.title('Charge Distribution on Sphere Surface along Z-Axis', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Coordinate z (cos θ)', fontsize=12)
    plt.ylabel('Surface Charge Density (Scaled)', fontsize=12)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300)
        print(f"Saved analytical comparison plot to {output_path}")
    else:
        plt.show()
    plt.close()

def plot_3d_sphere_plotly(data, dr=2.0, output_path=None):
    """
    Plot interactive 3D charge distribution on the sphere surface using Plotly.
    Saves as an HTML file if output_path is provided.
    """
    try:
        import plotly.graph_objects as go
        
        # Surface charge distribution trace
        traces = [go.Scatter3d(
            x=data['x'],
            y=data['y'],
            z=data['z'],
            mode='markers',
            marker=dict(
                size=2,
                color=data['charge'],
                colorscale='Viridis',
                colorbar=dict(title="Charge Density"),
                opacity=0.8
            ),
            name='Surface Charge'
        )]
        
        # Add external charge Q trace if dr is provided
        if dr is not None:
            traces.append(go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[float(dr)],
                mode='markers+text',
                marker=dict(
                    size=8,
                    color='red',
                    symbol='diamond'
                ),
                name='External Charge Q',
                text=['Q (ext)'],
                textposition='top center'
            ))
            # Add line from origin to external charge
            traces.append(go.Scatter3d(
                x=[0.0, 0.0],
                y=[0.0, 0.0],
                z=[0.0, float(dr)],
                mode='lines',
                line=dict(color='red', width=3, dash='dash'),
                name='Axis of Symmetry',
                showlegend=False
            ))
            
        fig = go.Figure(data=traces)
        
        fig.update_layout(
            title={
                'text': 'Interactive 3D Charge Distribution on Sphere',
                'y':0.95,
                'x':0.5,
                'xanchor': 'center',
                'yanchor': 'top'
            },
            scene=dict(
                xaxis_title='X-axis',
                yaxis_title='Y-axis',
                zaxis_title='Z-axis',
                aspectmode='data'
            ),
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        if output_path:
            # HTML format is ideal for interactive Plotly visualization
            html_path = output_path if output_path.endswith('.html') else output_path + '.html'
            fig.write_html(html_path)
            print(f"Saved interactive 3D Plotly plot to {html_path}")
        else:
            fig.show()
            
    except ImportError:
        print("Plotly is not installed. Skipping interactive 3D plot.")

def plot_3d_sphere_matplotlib(data, dr=2.0, output_path=None):
    """
    Plot static 3D charge distribution on the sphere surface using Matplotlib.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot sphere surface points
    scatter = ax.scatter(
        data['x'], data['y'], data['z'], 
        c=data['charge'], cmap='viridis', 
        s=3, alpha=0.7, label='Surface Charge'
    )
    
    # Plot external point charge Q
    if dr is not None:
        ax.scatter(0.0, 0.0, float(dr), color='red', s=60, marker='D', label='External Charge Q')
        # Add dashed axis line
        ax.plot([0.0, 0.0], [0.0, 0.0], [0.0, float(dr)], color='red', linestyle='--', linewidth=1.5, alpha=0.6)
        ax.text(0.0, 0.0, float(dr) + 0.1, 'Q (ext)', color='red', fontweight='bold', ha='center')
        
    ax.set_title('3D Charge Distribution on Sphere surface', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Keep aspect ratio square
    ax.set_box_aspect([1, 1, 1])
    
    # Add colorbar
    cbar = fig.colorbar(scatter, ax=ax, pad=0.1, shrink=0.6)
    cbar.set_label('Charge Density', fontsize=11)
    
    ax.legend(loc='best', fontsize=10)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300)
        print(f"Saved static 3D Matplotlib plot to {output_path}")
    else:
        plt.show()
    plt.close()
