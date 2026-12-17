"""ANSYS MAPDL *SMAT → *EXPORT, ..., MMF / Sparse Matrix Market files."""

from pathlib import Path

from scipy.io import mmread

from .matrices import FEMatrices


class _FortranExponents:
    """保留首行的 coordinate / Normalize D exponents only after the MMF banner."""

    def __init__(self, stream):
        self.stream = stream
        banner = stream.readline()
        fields = banner.lower().split()
        if len(fields) != 5 or fields[2] != b"coordinate" or fields[3] not in (b"real", b"integer"):
            raise ValueError(f"{stream.name}: expected a real-valued coordinate Matrix Market file")
        self.banner_left = len(banner)
        stream.seek(0)

    def read(self, size=-1):
        # SciPy 1.17 may silently read 1.0D+06 as 1.0. Convert in bounded chunks.
        data = self.stream.read(size)
        skip = min(self.banner_left, len(data))
        self.banner_left -= skip
        return data[:skip] + data[skip:].replace(b"D", b"E").replace(b"d", b"e")


def _read_matrix(path):
    with Path(path).open("rb") as stream:
        # 按文件头展开对称项 / mmread already expands symmetric storage.
        return mmread(_FortranExponents(stream)).tocsr()


def read_ansys(mass, stiffness, damping=None, *, dofs=None):
    """Read real MMF exports from the same constrained system in solver order.

    文件不含节点标签。dofs[i] 为第 i 行的 (节点号, 分量)，例如 (42, "UX")。
    The optional physical DOF map must follow equation order, not sorted node IDs.
    """
    return FEMatrices(
        M=_read_matrix(mass),
        K=_read_matrix(stiffness),
        C=None if damping is None else _read_matrix(damping),
        dofs=dofs,
    )
