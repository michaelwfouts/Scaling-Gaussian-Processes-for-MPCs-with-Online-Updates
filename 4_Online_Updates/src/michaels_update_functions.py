import numpy as np
import math
import numpy as np
import itertools
import math
from numpy import linalg as LA
from scipy.linalg import eigh
import numpy as np
import itertools
import sys
from scipy.stats import entropy

def evaluate_basis_cubic_splines(coeffs, x):
    """Evaluate cubic spline basis function"""
    return coeffs[0] + coeffs[1]*x + coeffs[2]*x**2 + coeffs[3]*x**3

def evaluate_basis_bernoulli(coeffs, x):
    """Evaluate Bernoulli polynomial basis function"""
    # Add your Bernoulli polynomial evaluation logic here
    # This is a placeholder - replace with your actual implementation
    return sum(c * (x**i) for i, c in enumerate(coeffs))

def build_design_matrix(inputs, phis, Xin, discmtx, phind, xsm, kernel='Cubic Splines'):
    """
    Build the design matrix X for the regression model using a specified kernel.

    This function constructs the design matrix, where each column corresponds to a basis function
    from a specified kernel (e.g., Cubic Splines or Bernoulli Polynomials). The values in the
    matrix are the evaluations of these basis functions at the given input points. The function
    handles both single and multi-dimensional interactions as defined by the `discmtx`
    (interaction matrix).

    Parameters:
    -----------
    inputs : numpy array
        Normalized inputs (parameters and model inputs) with shape `(minp, ninp)`.
    phis : list or numpy array
        A data structure containing the coefficients for the basis functions. The structure
        depends on the chosen `kernel`. For 'Cubic Splines', it's a nested list of coefficients
        for each segment. For 'Bernoulli Polynomials', it's a list of coefficients.
    Xin : numpy array
        A pre-defined design matrix.  If a portion of the model is already solved for, to prevent
        the calculations from being repeated, this gives the evaluation values so only 
        the new basis functions need to be evaluated. If `Xin` is empty, everything will be 
        calculated.
    discmtx : numpy array
        The interaction matrix that defines which basis functions (from `phis`) are combined
        to form the columns of the design matrix. Each row of `discmtx` corresponds to a
        basis function in the design matrix, and the values in the row indicate which
        single-variable basis functions are to be multiplied together. A value of 0 indicates
        no interaction for that input variable.
    phind : numpy array
        Phase indices that map each input point to a specific segment of the basis function.
        Used primarily for 'Cubic Splines'.
    xsm : numpy array
        Scaled input values, which are used to evaluate the basis functions.
    kernel : str, optional
        The type of basis function to use. Supported options are 'Cubic Splines' and
        'Bernoulli Polynomials'. Defaults to 'Cubic Splines'.

    Returns:
    --------
    X : numpy array
        The constructed design matrix with shape `(minp, mmtx + 1)`.
    mmtx : int
        The number of basis functions (columns) generated from the interaction matrix.
        Note that the final design matrix `X` will have `mmtx + 1` columns if `Xin`
        is an empty array, accounting for the intercept.
    """
    kernels = ['Cubic Splines', 'Bernoulli Polynomials']
    
    def evaluate_basis(coeffs, x):
        if kernel == kernels[0]:
            return evaluate_basis_cubic_splines(coeffs, x)
        elif kernel == kernels[1]:
            return evaluate_basis_bernoulli(coeffs, x)
        else:
            raise ValueError(f"Unknown kernel: {kernel}")
    
    minp, ninp = np.shape(inputs)
    
    if np.shape(discmtx) == ():
        mmtx = 1
    else:
        mmtx, null = np.shape(discmtx)

    if np.size(Xin) == 0:
        Xin = np.ones((minp, 1))
        mxin, nxin = np.shape(Xin)
    else:
        mxin, nxin = np.shape(Xin)
    
    if mmtx - nxin < 0:
        X = Xin
    else:
        X = np.append(Xin, np.zeros((minp, mmtx - nxin)), axis=1)

    # The loop constructs the columns of X corresponding to the basis functions defined by discmtx.
    for i in range(minp):
        for j in range(nxin, mmtx + 1):
            null, nxin2 = np.shape(X)
            if j == nxin2:
                X = np.append(X, np.zeros((minp, 1)), axis=1)

            phi = 1

            for k in range(ninp):
                if np.shape(discmtx) == ():
                    num = discmtx
                else:
                    num = discmtx[j - 1][k]

                if num != 0:
                    nid = int(num - 1)

                    if kernel == kernels[0]:
                        coeffs = [phis[nid][order][phind[i, k]] for order in range(4)]
                    elif kernel == kernels[1]:
                        coeffs = phis[nid]
                    
                    phi = phi * evaluate_basis(coeffs, xsm[i, k])

            X[i][j] = phi

    X = X[:, 0:mmtx + 1]
    return X, mmtx

def gibbs_Xin_update(sigsqd0, inputs, data, phis, Xin, discmtx, a, b, atau, btau, phind, xsm, \
                        mu_old, Sigma_old, draws):
    """
    This version of the sampler increases efficiency by accepting an set of
    inputs 'Xin' (matrix of data evaluated at basis function combinations)
    derived from earlier iterations.

    'sigsqd0' is the initial guess for the obs error variance

    'inputs' is the set of normalized inputs -- both parameters and model
    inputs -- with columns corresponding to inputs and rows the different
    experimental designs

    'data' are the experimental results: column vector, with entries
    corresponding to rows of 'inputs'

    'phis' are a data structure with the spline coefficients for the basis
    functions, built with 'BasisSpline.txt' and 'splineloader' or
    'splineconvert'

    'discmtx' is the interaction matrix for the bss-anova function -- rows
    are terms in the function and columns are inputs (cols should line up
    with cols in 'inputs'

    'a' and 'b' are the parameters of the ig distribution for the
    observation error variance of the data

    'atau' and 'btau' are the parameters of the ig distribution for the 'tau
    squared' parameter: the variance of the beta priors

    'mu_old' and 'Sigma_old' are the means and covariance matrix respectively
    of the priors of the previous model being updated.

    'draws' is the total number of draws
    """

    X, mmtx = build_design_matrix(inputs, phis, Xin, discmtx, phind, xsm, kernel='Cubic Splines')

    # Once X is evaluated at the new data points, three different conditions are evaluated to
    # determine the appropriate methodology to pursue.  They are:
    # 1) No given mean or covariance strong prior (first time model)
    # 2) Re-evaluate model with strong prior, but same number of terms
    # 3) Create new terms for model given a strong prior

    # Case 1) New Model
    if np.size(mu_old) == 0:
        # initialize tausqd at the mode of its prior: the inverse of the mode of
        # sigma squared, such that the initial variance for the betas is 1
        # Start both at the mode of the prior


        tausqd = 1 / sigsqd0

        XtX = np.transpose(X).dot(X)

        Xty = np.transpose(X).dot(data)

        # See the link https://stackoverflow.com/questions/8765310/scipy-linalg-eig-return-complex-eigenvalues-for-covariance-matrix
        Lamb, Q = eigh(
            XtX)  # using scipy eigh function to avoid generation of imaginary values due to numerical errors
        # Lamb, Q = LA.eig(XtX)

        Lamb_inv = np.diag(1 / Lamb)

        betahat = Q.dot(Lamb_inv).dot(np.transpose(Q)).dot(Xty)
        # This is sum squared error, not just squared error or L2 Norm
        squerr = LA.norm(data - X.dot(betahat)) ** 2

        astar = a + 1 + len(data) / 2 + (mmtx + 1) / 2
        atau_star = atau + mmtx / 2

        dtd = np.transpose(data).dot(data)

        # Gibbs iterations

        betas = np.zeros((draws, mmtx + 1))
        sigs = np.zeros((draws, 1))
        taus = np.zeros((draws, 1))
        sigsqd = sigsqd0

        lik = np.zeros((draws, 1))
        n = len(data)

        for k in range(draws):
            # Step 1: Hold sigma squared and tau squared constant
            # This is to get the inverse of the new covariance
            Lamb_tausqd = np.diag(Lamb) + (1 / tausqd) * np.identity(mmtx + 1)
            Lamb_tausqd_inv = np.diag(1 / np.diag(Lamb_tausqd))

            # What does mun (mu new)
            mun = Q.dot(Lamb_tausqd_inv).dot(np.transpose(Q)).dot(Xty)
            S = Q.dot(np.diag(np.diag(Lamb_tausqd_inv) ** (1 / 2)))

            vec = np.random.normal(loc=0, scale=1, size=(mmtx + 1, 1))  # drawing from normal distribution
            betas[k][:] = np.transpose(mun + sigsqd ** (1 / 2) * (S).dot(vec))

            # Components for the likelihood
            comp1 = -(n / 2) * np.log(sigsqd)
            comp2 = np.transpose(betahat) - betas[k][:]
            comp3 = betahat - np.reshape(betas[k][:], (len(betas[k][:]), 1))
            # forcing array into a column for comp3, np.transpose not effective
            lik[k] = comp1 - (squerr + comp2.dot(XtX).dot(comp3)) / (2 * sigsqd)

            # vecc is difference between mu new and betas calculated
            vecc = mun - np.reshape(betas[k][:], (len(betas[k][:]), 1))

            # Step 2: Hold Beta and tau squared constant, calculate sigma squared
            comp1 = 0.5 * np.transpose(vecc)
            comp2 = (XtX + (1 / tausqd) * np.identity(mmtx + 1)).dot(vecc)
            comp3 = 0.5 * np.transpose(mun).dot(Xty)

            bstar = b + comp1.dot(comp2) + 0.5 * dtd - comp3;

            # Returning a 'not a number' constant if bstar is negative, which would
            # cause np.random.gamma to return a ValueError
            if bstar < 0:
                sigsqd = math.nan
            else:
                sigsqd = 1 / np.random.gamma(astar, 1 / bstar)

            sigs[k] = sigsqd

            # Step 3: Hold Beta and sigma squared constant, calculate tau squared
            btau_star = (1 / (2 * sigsqd)) * (
                betas[k][:].dot(np.reshape(betas[k][:], (len(betas[k][:]), 1)))) + btau

            tausqd = 1 / np.random.gamma(atau_star, 1 / btau_star)
            taus[k] = tausqd

        # Calculate the evidence (BIC)
        ev = (mmtx + 1) * np.log(n) - 2 * np.max(lik)

        X = X[:, 0:mmtx]

        return betas, sigs, taus, X, ev

    # Case 2) Given Strong Prior (Old Model), no new terms
    elif np.shape(mu_old)[1] == mmtx + 1:
        print('same')
        # seperate into a section with X_old and X_new based on the existing
        # parameters noted in Xin

        null, num_old_terms = np.shape(mu_old)

        length_old = num_old_terms

        X_old = X

        # initialize tausqd at the mode of its prior: the inverse of the mode of
        # sigma squared, such that the initial variance for the betas is 1
        # Start both at the mode of the prior
        tausqd = 1 / sigsqd0

        # Precompute Terms related to 'old' values
        XotXo = np.asmatrix(np.transpose(X_old).dot(X_old))

        Xoty = np.transpose(X_old).dot(data)

        Sigma_old_inverse = np.linalg.inv(Sigma_old)

        # Precompute terms for sigma squared and tau squared
        astar = a + len(data) / 2 + (mmtx + 1) / 2
        atau_star = atau + (mmtx + 1) / 2

        yty = np.transpose(data).dot(data)
        ytXo = np.transpose(data).dot(X_old)

        # Gibbs iterations

        betas_old = np.asmatrix(np.zeros((draws, num_old_terms)))
        sigs = np.zeros((draws, 1))
        taus = np.zeros((draws, 1))
        sigsqd = sigsqd0

        lik = np.zeros((draws, 1))
        n = len(data)

        mu_old = mu_old.transpose()

        for k in range(draws):
            # Step 1: Hold betas_new, sigma squared, and tau squared constant. Get betas_old
            Sigma_old_inverse_post = XotXo + (1 / tausqd) * Sigma_old_inverse
            Sigma_old_post = np.linalg.inv(Sigma_old_inverse_post)

            # See the link https://stackoverflow.com/questions/8765310/scipy-linalg-eig-return-complex-eigenvalues-for-covariance-matrix
            Lamb_old, Q_old = eigh(XotXo + (
                        1 / tausqd) * Sigma_old_inverse)  # using scipy eigh function to avoid generation of imaginary values due to numerical errors
            # Lamb_tausqd_inv_old = np.diag(np.linalg.inv((np.diag(Lamb_old))))
            Lamb_tausqd_inv_old = 1/Lamb_old

            # Mean of distribution
            mu_old_first_part = (Xoty + (1 / tausqd * Sigma_old_inverse).dot(mu_old))
            mu_old_post = Sigma_old_post.dot(mu_old_first_part)
            # print('Sigma_old_inverse.dot(mu_old)', Sigma_old_inverse.dot(mu_old))
            S_old = Q_old.dot((np.diag(Lamb_tausqd_inv_old) ** (1 / 2)))

            # Random draw for sampling
            vec_old = np.random.normal(loc=0, scale=1, size=(length_old, 1))  # drawing from normal distribution
            betas_old[k][:] = np.transpose(mu_old_post + sigsqd ** (1 / 2) * (S_old).dot(vec_old))

            # Step 2: Hold betas_old, betas_new, and tau squared constant, calculate sigma squared
            comp1 = 0.5 * (yty - ytXo.dot(betas_old[k][:].transpose()))
            comp2 = 0.5 * (-(betas_old[k][:]).dot(Xoty) + (betas_old[k][:]).dot(XotXo).dot(
                betas_old[k][:].transpose()))
            comp3 = 0.5 * (1 / tausqd) * (
                        (betas_old[k][:]).dot(Sigma_old_inverse).dot(betas_old[k][:].transpose()) - (
                betas_old[k][:]).dot(Sigma_old_inverse).dot(mu_old))
            comp4 = 0.5 * (1 / tausqd) * (-np.transpose(mu_old).dot(Sigma_old_inverse).dot(
                betas_old[k][:].transpose()) + np.transpose(mu_old).dot(Sigma_old_inverse).dot(mu_old))

            bstar = comp1 + comp2 + comp3 + comp4 + b
            # Returning a 'not a number' constant if bstar is negative, which would
            # cause np.random.gamma to return a ValueError
            if bstar < 0:
                sigsqd = math.nan
            else:
                sigsqd = 1 / np.random.gamma(astar, 1 / bstar.item())

            sigs[k] = sigsqd

            # Step 3: Hold betas_old, betas_new, and sigma squared constant, calculate tau squared
            comp1 = 0.5 * (1 / sigsqd) * (
                        (betas_old[k][:]).dot(Sigma_old_inverse).dot(betas_old[k][:].transpose()) - (
                betas_old[k][:]).dot(Sigma_old_inverse).dot(mu_old))
            comp2 = 0.5 * (1 / sigsqd) * (-np.transpose(mu_old).dot(Sigma_old_inverse).dot(
                betas_old[k][:].transpose()) + np.transpose(mu_old).dot(Sigma_old_inverse).dot(mu_old))

            btau_star = comp1 + comp2 + btau

            tausqd = 1 / np.random.gamma(atau_star, 1 / btau_star)
            taus[k] = tausqd

            # Step 5: for BIC, calculate the Natural Log Likelihood
            comp1 = -(n / 2) * np.log(sigsqd)
            comp2 = yty - ytXo.dot(betas_old[k][:].transpose())
            comp3 = -(betas_old[k][:]).dot(Xoty) + (betas_old[k][:]).dot(XotXo).dot(betas_old[k][:].transpose())

            lik[k] = comp1 - 0.5 / sigsqd * (comp2 + comp3)

        # Calculate the evidence (BIC)
        ev = (mmtx + 1) * np.log(n) - 2 * max(lik)

        # Updated X matrix, not differentiated between old and new though
        X = X[:, 0:mmtx]

        betas = betas_old

        return betas, sigs, taus, X, ev

    # Case 3) Give Strong Prior (Old Model), creating new terms
    elif np.shape(mu_old)[1] < mmtx + 1:
        print('new')
        # seperate into a section with X_old and X_new based on the existing
        # parameters noted in Xin

        null, num_old_terms = np.shape(mu_old)

        length_old = num_old_terms
        length_new = mmtx - num_old_terms + 1

        X_old = X[:, 0:length_old]
        X_new = X[:, length_old: length_old + length_new]

        # initialize tausqd at the mode of its prior: the inverse of the mode of
        # sigma squared, such that the initial variance for the betas is 1
        # Start both at the mode of the prior
        tausqd = 1 / sigsqd0


        # Precompute Terms related to 'old' values
        XotXo = np.asmatrix(np.transpose(X_old).dot(X_old))

        Xoty = np.transpose(X_old).dot(data)

        Sigma_old_inverse = np.linalg.inv(Sigma_old)
        Sigma_old_inverse_post = XotXo + Sigma_old_inverse
        Sigma_old_post = np.linalg.inv(Sigma_old_inverse_post)

        # See the link https://stackoverflow.com/questions/8765310/scipy-linalg-eig-return-complex-eigenvalues-for-covariance-matrix
        Lamb_old, Q_old = eigh(
            XotXo + Sigma_old_inverse)  # using scipy eigh function to avoid generation of imaginary values due to numerical errors
        # Lamb, Q = LA.eig(XtX)

        # Lamb_old_inv = np.diag(1/Lamb_old)

        # betahat_old = Q_old.dot(Lamb_old_inv).dot(np.transpose(Q_old)).dot(Xoty)
        # This is sum squared error, not just squared error or L2 Norm
        # squerr_old = LA.norm(data - X_old.dot(betahat_old)) ** 2

        # Precompute Terms related to 'new' values
        XntXn = np.transpose(X_new).dot(X_new)

        Xnty = np.transpose(X_new).dot(data)

        # See the link https://stackoverflow.com/questions/8765310/scipy-linalg-eig-return-complex-eigenvalues-for-covariance-matrix
        Lamb_new, Q_new = eigh(
            XntXn)  # using scipy eigh function to avoid generation of imaginary values due to numerical errors
        # Lamb, Q = LA.eig(XtX)

        # Lamb_new_inv = np.diag(np.linalg.inv(Lamb_new))

        # betahat_new = Q_new.dot(Lamb_new_inv).dot(np.transpose(Q_new)).dot(Xnty)
        # This is sum squared error, not just squared error or L2 Norm
        # squerr_new = LA.norm(data - X_new.dot(betahat_new)) ** 2

        XotXn = np.transpose(X_old).dot(X_new)
        XntXo = np.transpose(X_new).dot(X_old)

        # Sigma_old_inverse = np.linalg.inv(Sigma_old)
        # Sigma_old_inverse_post = XotXo+Sigma_old_inverse
        # Sigma_old_post = np.linalg.inv(Sigma_old_inverse_post)
        # print('Sigma Old Post', Sigma_old_post)

        # Lamb_tausqd_old = np.diag(Lamb_old) + Sigma_old
        # Lamb_tausqd_inv_old = np.diag(np.linalg.inv((np.diag(Lamb_old))))
        Lamb_tausqd_inv_old = 1/Lamb_old
        # print('Lamb_tausqd_old', np.shape(Lamb_tausqd_old))
        # print('Lamb_tausqd_inv_old', np.shape(Lamb_tausqd_inv_old))
        # print('Q_old', np.shape(Q_old))

        # Precompute terms for sigma squared and tau squared
        astar = a + len(data) / 2 + (mmtx + 1) / 2
        atau_star = atau + (length_new) / 2

        yty = np.transpose(data).dot(data)
        ytXo = np.transpose(data).dot(X_old)
        ytXn = np.transpose(data).dot(X_new)

        # Gibbs iterations

        betas_old = np.asmatrix(np.zeros((draws, num_old_terms)))
        betas_new = np.asmatrix(np.zeros((draws, mmtx - num_old_terms + 1)))
        sigs = np.zeros((draws, 1))
        taus = np.zeros((draws, 1))
        sigsqd = sigsqd0

        lik = np.zeros((draws, 1))
        n = len(data)

        mu_old = mu_old.transpose()

        for k in range(draws):
            # Step 1: Hold betas_new, sigma squared, and tau squared constant. Get betas_old

            # Mean of distribution
            mu_old_first_part = (Xoty - XotXn.dot(betas_new[k - 1].transpose())) + Sigma_old_inverse.dot(mu_old)
            mu_old_post = Sigma_old_post.dot(mu_old_first_part)
            S_old = Q_old.dot((np.diag(Lamb_tausqd_inv_old) ** (1 / 2)))
            # S_old = Q_old.dot(np.diag(Lamb_tausqd_inv_old ** (1 / 2)))


            vec_old = np.random.normal(loc=0, scale=1, size=(length_old, 1))  # drawing from normal distribution
            betas_old[k][:] = np.transpose(mu_old_post + sigsqd ** (1 / 2) * (S_old).dot(vec_old))

            # Step 2: Hold betas_old, sigma squared, and tau squared constant. Get betas_new
            # This is to get the inverse of the new covariance
            # Lamb_tausqd_new = np.diag(Lamb_new) + (1 / tausqd) * np.identity(length_new)
            # Lamb_tausqd_inv_new = np.diag(np.linalg.inv(Lamb_tausqd_new))
            

            # Mean of distribution
            mu_new_first_part = Xnty - XntXo.dot(betas_old[k].transpose())
            Sigma_new_inverse_post = XntXn + (1 / tausqd) * np.identity(length_new) # 1e-5 to increase variance prior
            mu_new_post = (np.linalg.inv(Sigma_new_inverse_post)).dot(mu_new_first_part)
            Lamb_new, Q_new = eigh(Sigma_new_inverse_post)
            Lamb_tausqd_inv_new = 1/Lamb_new
            S_new = Q_new.dot((np.diag(Lamb_tausqd_inv_new) ** (1 / 2)))

            vec_new = np.random.normal(loc=0, scale=1, size=(length_new, 1))  # drawing from normal distribution
            betas_new[k][:] = np.transpose(mu_new_post + sigsqd ** (1 / 2) * (S_new).dot(vec_new))

            # Step 3: Hold betas_old, betas_new, and tau squared constant, calculate sigma squared
            comp1 = 0.5 * (yty - ytXo.dot(betas_old[k][:].transpose()) - ytXn.dot(betas_new[k][:].transpose()))
            comp2 = 0.5 * (-(betas_old[k][:]).dot(Xoty) + (betas_old[k][:]).dot(XotXo).dot(
                betas_old[k][:].transpose()) + (betas_old[k][:]).dot(XotXn).dot(betas_new[k][:].transpose()))
            comp3 = 0.5 * (-(betas_new[k][:]).dot(Xnty) + (betas_new[k][:]).dot(XntXo).dot(
                betas_old[k][:].transpose()) + (betas_new[k][:]).dot(XntXn).dot(betas_new[k][:].transpose()))
            comp4 = 0.5 / tausqd * ((betas_new[k][:]).dot(betas_new[k][:].transpose()))
            comp5 = 0.5 * ((betas_old[k][:]).dot(Sigma_old_inverse).dot(betas_old[k][:].transpose()) - (
            betas_old[k][:]).dot(Sigma_old_inverse).dot(mu_old))
            comp6 = 0.5 * (-np.transpose(mu_old).dot(Sigma_old_inverse).dot(
                betas_old[k][:].transpose()) + np.transpose(mu_old).dot(Sigma_old_inverse).dot(mu_old))

            bstar = comp1 + comp2 + comp3 + comp4 + comp5 + comp6 + b
            # Returning a 'not a number' constant if bstar is negative, which would
            # cause np.random.gamma to return a ValueError
            if bstar < 0:
                sigsqd = math.nan
            else:
                sigsqd = 1 / np.random.gamma(astar, 1 / bstar)

            sigs[k] = sigsqd

            # Step 4: Hold betas_old, betas_new, and sigma squared constant, calculate tau squared
            btau_star = (1 / (2 * sigsqd)) * (betas_new[k][:].dot(betas_new[k][:].transpose())) + btau

            tausqd = 1 / np.random.gamma(atau_star, 1 / btau_star)
            taus[k] = tausqd

            # Step 5: for BIC, calculate the Natural Log Likelihood
            comp1 = -(n / 2) * np.log(sigsqd)
            comp2 = yty - ytXo.dot(betas_old[k][:].transpose()) - ytXn.dot(betas_new[k][:].transpose())
            comp3 = -(betas_old[k][:]).dot(Xoty) + (betas_old[k][:]).dot(XotXo).dot(
                betas_old[k][:].transpose()) + (betas_old[k][:]).dot(XotXn).dot(betas_new[k][:].transpose())
            comp4 = -(betas_new[k][:]).dot(Xnty) + (betas_new[k][:]).dot(XntXo).dot(
                betas_old[k][:].transpose()) + (betas_new[k][:]).dot(XntXn).dot(betas_new[k][:].transpose())

            lik[k] = comp1 - 0.5 / sigsqd * (comp2 + comp3 + comp4)

        # Calculate the evidence (BIC)
        ev = (mmtx + 1) * np.log(n) - 2 * max(lik)

        # Updated X matrix, not differentiated between old and new though
        X = X[:, 0:mmtx]

        betas = np.concatenate((betas_old, betas_new), axis=1)

        return betas, sigs, taus, X, ev
    
def calc_bic_update(inputs, data, phis, Xin, discmtx, phind, xsm, mu_old, sigsqd0, Sigma_old, kernel='Cubic Splines'):
    """
    This version of the sampler increases efficiency by accepting an set of
    inputs 'Xin' (matrix of data evaluated at basis function combinations)
    derived from earlier iterations.

    'sigsqd0' is the initial guess for the obs error variance

    'inputs' is the set of normalized inputs -- both parameters and model
    inputs -- with columns corresponding to inputs and rows the different
    experimental designs

    'data' are the experimental results: column vector, with entries
    corresponding to rows of 'inputs'

    'phis' are a data structure with the spline coefficients for the basis
    functions, built with 'BasisSpline.txt' and 'splineloader' or
    'splineconvert'

    'discmtx' is the interaction matrix for the bss-anova function -- rows
    are terms in the function and columns are inputs (cols should line up
    with cols in 'inputs'

    'a' and 'b' are the parameters of the ig distribution for the
    observation error variance of the data

    'atau' and 'btau' are the parameters of the ig distribution for the 'tau
    squared' parameter: the variance of the beta priors

    'mu_old' and 'Sigma_old' are the means and covariance matrix respectively
    of the priors of the previous model being updated.

    'draws' is the total number of draws
    """

    X, mmtx = build_design_matrix(inputs, phis, Xin, discmtx, phind, xsm, kernel='Cubic Splines')

    # Once X is evaluated at the new data points, three different conditions are evaluated to
    # determine the appropriate methodology to pursue.  They are:
    # 1) No given mean or covariance strong prior (first time model)
    # 2) Re-evaluate model with strong prior, but same number of terms
    # 3) Create new terms for model given a strong prior

    # Case 1) New Model
    if np.size(mu_old) == 0:
        # Perform least squares regression to find coefficients.
        # The normal equations are X.T * X * beta_hat = X.T * y.
        XtX = np.transpose(X).dot(X)
        Xty = np.transpose(X).dot(data)
        
        # Solve for beta_hat using a stable method involving eigendecomposition.
        # (X.T*X)^-1 = Q * Lambda^-1 * Q.T
        Lamb, Q = eigh(XtX)
        Lamb_inv = np.diag(1 / Lamb)
        betahat = Q.dot(Lamb_inv).dot(np.transpose(Q)).dot(Xty)
        
        # Calculate BIC
        n = len(data)
        # Estimate the variance of the residuals (sigma^2_lik).
        siglik = np.var(data - np.matmul(X, betahat))
        # Calculate the log-likelihood (part of the BIC formula).
        lik = -(n / 2) * np.log(siglik) - (n - 1) / 2
        # The BIC formula is BIC = k * ln(n) - 2 * ln(L_hat).
        # Here, k is the number of parameters, which is (mmtx + 1).
        ev = (mmtx + 1) * np.log(n) - 2 * np.max(lik)
        
        return ev, betahat, X

    # Case 2) Given Strong Prior (Old Model), no new terms
    elif np.shape(mu_old)[1] == mmtx + 1:
        print('same')
        # Bayesian linear regression update with prior
        # Assume you have: mu_prior, Sigma_prior, sigma_noise from your existing model
        sigma_noise = np.sqrt(sigsqd0)
        # Prior precision matrix
        Sigma_prior_inv = np.linalg.inv(Sigma_old)

        # Posterior precision and covariance
        Sigma_post_inv = Sigma_prior_inv + (1/sigma_noise**2) * np.transpose(X).dot(X)
        Sigma_post = np.linalg.inv(Sigma_post_inv)

        # Posterior mean (this replaces your betahat)
        mu_post = Sigma_post.dot(
            Sigma_prior_inv.dot(mu_old.T) + (1/sigma_noise**2) * np.transpose(X).dot(data)
        )

        # 1. Correct effective parameters calculation
        # A robust way is to use the trace of the "hat matrix" equivalent
        # H_bayesian = (1/sigma_noise**2) * X @ Sigma_post @ X.T
        # effective_params = np.trace(H_bayesian)
        # Another, often more stable, way:
        effective_params = np.trace(np.eye(mu_post.shape[0]) - Sigma_post.dot(Sigma_prior_inv))
        
        # 2. Use posterior mean for predictions
        n = len(data)
        predictions = np.matmul(X, mu_post)
        residuals = data.flatten() - predictions.flatten()
        
        # 3. Correct log-likelihood calculation
        # Use the sum of squared residuals to find the MLE of the variance
        # Or, if you trust the `sigma_noise` from the prior, use that.
        # The BIC uses the maximum likelihood estimate of the model, so we calculate it here.
        rss = np.sum(np.square(residuals))
        mle_var = rss / n
        
        # Log-likelihood
        lik = -0.5 * n * np.log(2 * np.pi * mle_var) - (rss / (2 * mle_var))

        # Correct BIC formula with effective parameters
        # bic = effective_params * np.log(n) - 2 * lik
        bic = (mmtx + 1) * np.log(n) - 2 * lik


        return bic, mu_post, X

    # Case 3) Give Strong Prior (Old Model), creating new terms
    elif np.shape(mu_old)[1] < mmtx + 1:
        print('new')
        # Bayesian linear regression update with prior - NEW TERMS CASE
        sigma_noise = np.sqrt(sigsqd0)

        # Determine number of new terms
        n_old_terms = mu_old.shape[1] if mu_old.ndim > 1 else len(mu_old)
        n_total_terms = X.shape[1]
        n_new_terms = n_total_terms - n_old_terms

        # Augment the prior mean (new terms get zero mean)
        mu_old_flat = np.asarray(mu_old).ravel()  # Convert to array and flatten
        mu_old_augmented = np.hstack([mu_old_flat, np.zeros(n_new_terms)])

        # Augment the prior covariance matrix
        prior_var_new = 1.0  # You can adjust this value
        new_cov = prior_var_new * np.eye(n_new_terms)

        Sigma_old_augmented = np.block([
            [Sigma_old, np.zeros((n_old_terms, n_new_terms))],
            [np.zeros((n_new_terms, n_old_terms)), new_cov]
        ])

        # Use augmented prior
        Sigma_prior_inv = np.linalg.inv(Sigma_old_augmented)

        # Posterior precision and covariance
        Sigma_post_inv = Sigma_prior_inv + (1/sigma_noise**2) * np.transpose(X).dot(X)
        Sigma_post = np.linalg.inv(Sigma_post_inv)

        # Posterior mean
        mu_post = Sigma_post.dot(
            Sigma_prior_inv.dot(mu_old_augmented.reshape(-1, 1)) + 
            (1/sigma_noise**2) * np.transpose(X).dot(data)
        )

        # Effective parameters calculation
        effective_params = np.trace(np.eye(mu_post.shape[0]) - Sigma_post.dot(Sigma_prior_inv))

        # Rest of BIC calculation (same as before)
        n = len(data)
        predictions = np.matmul(X, mu_post)
        residuals = data.flatten() - predictions.flatten()

        rss = np.sum(np.square(residuals))
        mle_var = rss / n

        lik = -0.5 * n * np.log(2 * np.pi * mle_var) - (rss / (2 * mle_var))
        # bic = effective_params * np.log(n) - 2 * lik
        bic = (mmtx + 1) * np.log(n) - 2 * lik

        return bic, mu_post, X

    # Case 4) Something unexpected happens
    else:
        print('Error: No appropriate cases for evaluation found.')
        return