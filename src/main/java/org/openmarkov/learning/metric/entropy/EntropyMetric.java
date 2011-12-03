package org.openmarkov.learning.metric.entropy;

import java.util.HashMap;

import javax.swing.event.UndoableEditEvent;
import javax.swing.undo.UndoableEdit;

import org.openmarkov.core.action.AddLinkEdit;
import org.openmarkov.core.action.InvertLinkEdit;
import org.openmarkov.core.action.PNEdit;
import org.openmarkov.core.action.PNUndoableEditEvent;
import org.openmarkov.core.action.RemoveLinkEdit;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.learning.util.Util;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.ProbNode;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.Metric;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.annotation.MetricType;

/** This class implements the Entropy metric.
 * @author joliva
 * @author manuel
 * @author fjdiez
 * @version 1.0
 * @since OpenMarkov 1.0 */
@MetricType(name = "Entropy")
public class EntropyMetric extends Metric {
	
    /** HashMap with the entropy of each node. (We do not want to
     * recalculate the entropy of all the nodes of the net every time
     * we make an edition)*/
    protected HashMap<String, Double> nodesEntropies; 
    
    /** HashMap with the dimension of each node. (We do not want to
     * recalculate the dimension of all the nodes of the net every time
     * we make an edition)*/
    protected HashMap<String, Double> nodesDimensions;
    
    //Constructor
    /**
     * After constructing the metric, we evaluate the given net.
     * @param probNet <code>ProbNet</code> to evaluate.
     * @param cases <code>double[][]</code> database cases.
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    public EntropyMetric(ProbNet probNet, int[][] cases, double alpha) 
            throws NotEnoughMemoryException {
        super(probNet, cases, alpha);
        nodesEntropies = new HashMap<String, Double>();
        nodesDimensions = new HashMap<String, Double>();
    }

    @Override
    public double score (TablePotential tablePotential)
    {
        double nodeEntropy = 0;
        int numStates = tablePotential.getVariable (0).getNumStates ();
        double[] freq = tablePotential.getValues ();
        int position = 0;
        double n_ij;
        double n_ijk;
        
        //j-th configuration of the parents
        while (position < freq.length){
                n_ij=0;
                for (int k = 0; k < numStates; k++)
                    n_ij += freq[position+k];
                
                for (int k = 0; k < numStates; k++){
                    n_ijk = freq[position];
                    if (n_ijk > 0){
                        nodeEntropy += n_ijk * Math.log(n_ijk/n_ij);
                    }
                    position++;
                }
        }
        
        return nodeEntropy;
        
    }
}
